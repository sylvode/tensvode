//! Batched multi-token tiled GEMM GPU prefill for `MetalResidentDecodeSession`.
//!
//! When `token_ids.len() >= 4`, encodes prompt tokens in chunks of up to `B = 16` tokens per
//! weight read into ONE `MTLCommandBuffer` and ONE `MTLComputeCommandEncoder`, using batched
//! FP16/Q4_0 GEMM, batched RMSNorm, batched RoPE + FP16/INT8 KV-cache write, batched causal
//! multi-token GQA attention, and batched SwiGLU while skipping final RMSNorm, LM head, and
//! argmax for all non-frontier prompt tokens.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::sync::OnceLock;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        pipeline_from_library,
    };
    use crate::metal_resident::MetalResidentDecodeSession;
    use crate::metal_resident_quant::{
        Q4_0_BLOCK_ELEMS, ResidentKvFormat, ResidentWeightPrecision,
    };

    const PREFILL_BATCH_MIN_TOKENS: usize = 4;
    const PREFILL_CHUNK_SIZE: usize = 16;

    use crate::metal_resident_prefill_msl::MSL_RESIDENT_PREFILL_SOURCE;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchEmbedParams {
        batch: u32,
        hidden_dim: u32,
        vocab_size: u32,
        _pad: u32,
        token_ids: [u32; PREFILL_CHUNK_SIZE],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchRmsNormParams {
        batch: u32,
        hidden: u32,
        eps: f32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchGemmFp16Params {
        batch: u32,
        k: u32,
        n: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchGemmQ4Params {
        batch: u32,
        k: u32,
        n: u32,
        blocks_per_row: u32,
        has_bias: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchRopeKvParams {
        start_pos: u32,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_dim: u32,
        kv_dim: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchGqaCausalParams {
        start_pos: u32,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        gqa_ratio: u32,
        head_dim: u32,
        q_dim: u32,
        kv_dim: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BatchSwiGluParams {
        total_elems: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    struct PrefillPipelines {
        embed_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        fp16_gemm_bias_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        fp16_gemm_add_res_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q4_0_gemm_bias_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q4_0_gemm_add_res_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rope_kv_f16_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rope_kv_int8_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_causal_f16_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_causal_int8_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swiglu_batch_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    // SAFETY: Apple Metal `MTLComputePipelineState` objects are immutable and thread-safe for
    // concurrent command encoding across threads.
    unsafe impl Send for PrefillPipelines {}
    // SAFETY: See `Send` justification above; all stored pipeline objects are immutable.
    unsafe impl Sync for PrefillPipelines {}

    static PREFILL_PIPELINES: OnceLock<Result<PrefillPipelines, CoreError>> = OnceLock::new();

    impl PrefillPipelines {
        fn get_or_compile(device: &ProtocolObject<dyn MTLDevice>) -> CoreResult<&'static Self> {
            match PREFILL_PIPELINES.get_or_init(|| Self::compile(device)) {
                Ok(psos) => Ok(psos),
                Err(err) => Err(err.clone()),
            }
        }

        fn compile(device: &ProtocolObject<dyn MTLDevice>) -> CoreResult<Self> {
            let lib = compile_library(device, MSL_RESIDENT_PREFILL_SOURCE)?;
            Ok(Self {
                embed_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_embed_f16_batch",
                )?,
                rmsnorm_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_rmsnorm_batch",
                )?,
                fp16_gemm_bias_pso: pipeline_from_library(device, &lib, "fp16_gemm_batch_bias")?,
                fp16_gemm_add_res_pso: pipeline_from_library(
                    device,
                    &lib,
                    "fp16_gemm_batch_add_res",
                )?,
                q4_0_gemm_bias_pso: pipeline_from_library(device, &lib, "q4_0_gemm_batch_bias")?,
                q4_0_gemm_add_res_pso: pipeline_from_library(
                    device,
                    &lib,
                    "q4_0_gemm_batch_add_res",
                )?,
                rope_kv_f16_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_rope_kv_write_f16_batch",
                )?,
                rope_kv_int8_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_rope_kv_write_int8_batch",
                )?,
                gqa_causal_f16_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_gqa_causal_f16kv_batch",
                )?,
                gqa_causal_int8_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_gqa_causal_int8kv_batch",
                )?,
                swiglu_batch_pso: pipeline_from_library(
                    device,
                    &lib,
                    "tv_msl_prefill_swiglu_batch",
                )?,
            })
        }
    }

    struct PrefillScratchBuffers {
        hidden_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        normed_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        q_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        k_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        v_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        attn_out_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        gate_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        up_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    }

    impl PrefillScratchBuffers {
        fn allocate(
            device: &ProtocolObject<dyn MTLDevice>,
            max_batch: usize,
            hidden_dim: usize,
            q_dim: usize,
            kv_dim: usize,
            ffn_dim: usize,
        ) -> CoreResult<Self> {
            let f32_bytes = core::mem::size_of::<f32>();
            let hidden_bytes = max_batch
                .checked_mul(hidden_dim)
                .and_then(|n| n.checked_mul(f32_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "prefill hidden buffer size overflow",
                ))?;
            let q_bytes = max_batch
                .checked_mul(q_dim)
                .and_then(|n| n.checked_mul(f32_bytes))
                .ok_or(CoreError::InvalidLayout("prefill q buffer size overflow"))?;
            let kv_bytes = max_batch
                .checked_mul(kv_dim)
                .and_then(|n| n.checked_mul(f32_bytes))
                .ok_or(CoreError::InvalidLayout("prefill kv buffer size overflow"))?;
            let ffn_bytes = max_batch
                .checked_mul(ffn_dim)
                .and_then(|n| n.checked_mul(f32_bytes))
                .ok_or(CoreError::InvalidLayout("prefill ffn buffer size overflow"))?;

            Ok(Self {
                hidden_buf: alloc_shared_buffer(device, hidden_bytes)?,
                normed_buf: alloc_shared_buffer(device, hidden_bytes)?,
                q_buf: alloc_shared_buffer(device, q_bytes)?,
                k_buf: alloc_shared_buffer(device, kv_bytes)?,
                v_buf: alloc_shared_buffer(device, kv_bytes)?,
                attn_out_buf: alloc_shared_buffer(device, q_bytes)?,
                gate_buf: alloc_shared_buffer(device, ffn_bytes)?,
                up_buf: alloc_shared_buffer(device, ffn_bytes)?,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_batch_rmsnorm(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        params: &BatchRmsNormParams,
        batch: usize,
    ) {
        let grid = MtlSize {
            width: batch,
            height: 1,
            depth: 1,
        };
        let tg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: Active `MTLComputeCommandEncoder`, valid compiled PSO and resident buffers.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: y, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(params).cast::<c_void>(),
                length: core::mem::size_of::<BatchRmsNormParams>(),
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
    fn encode_batch_gemm_bias(
        encoder: &AnyObject,
        psos: &PrefillPipelines,
        precision: ResidentWeightPrecision,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        bias: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        batch: usize,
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
        match precision {
            ResidentWeightPrecision::Fp16 => {
                let params = BatchGemmFp16Params {
                    batch: batch as u32,
                    k: k as u32,
                    n: n as u32,
                    has_bias: u32::from(has_bias),
                };
                // SAFETY: Active encoder, valid PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*psos.fp16_gemm_bias_pso];
                    let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![encoder, setBuffer: bias, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![encoder, setBuffer: y, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<BatchGemmFp16Params>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: grid,
                        threadsPerThreadgroup: tg
                    ];
                }
            }
            ResidentWeightPrecision::Q4_0 => {
                let params = BatchGemmQ4Params {
                    batch: batch as u32,
                    k: k as u32,
                    n: n as u32,
                    blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                    has_bias: u32::from(has_bias),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                // SAFETY: Active encoder, valid PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*psos.q4_0_gemm_bias_pso];
                    let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![encoder, setBuffer: bias, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![encoder, setBuffer: y, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<BatchGemmQ4Params>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: grid,
                        threadsPerThreadgroup: tg
                    ];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_batch_gemm_add_res(
        encoder: &AnyObject,
        psos: &PrefillPipelines,
        precision: ResidentWeightPrecision,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        hidden: &ProtocolObject<dyn MTLBuffer>,
        batch: usize,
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
        match precision {
            ResidentWeightPrecision::Fp16 => {
                let params = BatchGemmFp16Params {
                    batch: batch as u32,
                    k: k as u32,
                    n: n as u32,
                    has_bias: 0,
                };
                // SAFETY: Active encoder, valid PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*psos.fp16_gemm_add_res_pso];
                    let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![encoder, setBuffer: hidden, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<BatchGemmFp16Params>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: grid,
                        threadsPerThreadgroup: tg
                    ];
                }
            }
            ResidentWeightPrecision::Q4_0 => {
                let params = BatchGemmQ4Params {
                    batch: batch as u32,
                    k: k as u32,
                    n: n as u32,
                    blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                    has_bias: 0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                // SAFETY: Active encoder, valid PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*psos.q4_0_gemm_add_res_pso];
                    let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![encoder, setBuffer: hidden, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<BatchGemmQ4Params>(),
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
    }

    impl MetalResidentDecodeSession {
        /// Encodes all `token_ids` at sequence positions `start_pos .. start_pos + token_ids.len()`
        /// through all Transformer layers in ONE SINGLE `MTLCommandBuffer`, populating the GPU KV
        /// cache while completely skipping final RMSNorm, LM head, and argmax.
        ///
        /// Uses the batched multi-token tiled GEMM path (chunks of up to 16 tokens per weight
        /// read) whenever `token_ids.len() >= 4`.
        pub fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
            if token_ids.is_empty() {
                return Ok(());
            }
            let end_pos = start_pos
                .checked_add(token_ids.len())
                .ok_or(CoreError::InvalidLayout("prefill position overflow"))?;
            if end_pos > self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "prefill positions exceed ResidentTransformerSpec.max_seq_len",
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

            if token_ids.len() < PREFILL_BATCH_MIN_TOKENS {
                return self.prefill_tokens_sequential(token_ids, start_pos, end_pos);
            }

            let psos = PrefillPipelines::get_or_compile(&self.device)?;
            let max_chunk = token_ids.len().min(PREFILL_CHUNK_SIZE);
            let q_dim = self.spec.q_dim();
            let kv_dim = self.spec.kv_dim();
            let scratch = PrefillScratchBuffers::allocate(
                &self.device,
                max_chunk,
                self.spec.hidden_dim,
                q_dim,
                kv_dim,
                self.spec.ffn_dim,
            )?;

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

            let mut chunk_offset = 0usize;
            for chunk in token_ids.chunks(PREFILL_CHUNK_SIZE) {
                self.encode_batched_prefill_chunk(
                    &encoder,
                    psos,
                    &scratch,
                    chunk,
                    start_pos + chunk_offset,
                )?;
                chunk_offset += chunk.len();
            }

            // SAFETY: Ends the single compute command encoder for this batched prefill command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = end_pos;
            Ok(())
        }

        /// Runs a single-pass Metal GPU-resident forward pass over `token_ids` starting at
        /// `start_pos` with **zero LM-head GEMV**, applies `final_norm` on GPU to the last token,
        /// and reads ONLY `[hidden_dim]` floats from unified memory.
        pub fn prefill_final_norm_hidden(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            if token_ids.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "MetalResidentDecodeSession::prefill_final_norm_hidden requires non-empty tokens",
                ));
            }
            let end_pos = start_pos
                .checked_add(token_ids.len())
                .ok_or(CoreError::InvalidLayout("prefill position overflow"))?;
            if end_pos > self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "prefill positions exceed ResidentTransformerSpec.max_seq_len",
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

            let psos = PrefillPipelines::get_or_compile(&self.device)?;
            let max_chunk = token_ids.len().min(PREFILL_CHUNK_SIZE);
            let hidden_dim = self.spec.hidden_dim;
            let q_dim = self.spec.q_dim();
            let kv_dim = self.spec.kv_dim();
            let scratch = PrefillScratchBuffers::allocate(
                &self.device,
                max_chunk,
                hidden_dim,
                q_dim,
                kv_dim,
                self.spec.ffn_dim,
            )?;

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            let mut chunk_offset = 0usize;
            let mut last_chunk_len = 0usize;
            for chunk in token_ids.chunks(PREFILL_CHUNK_SIZE) {
                self.encode_batched_prefill_chunk(
                    &encoder,
                    psos,
                    &scratch,
                    chunk,
                    start_pos + chunk_offset,
                )?;
                last_chunk_len = chunk.len();
                chunk_offset += chunk.len();
            }

            let norm_params = BatchRmsNormParams {
                batch: last_chunk_len as u32,
                hidden: hidden_dim as u32,
                eps: self.spec.rms_eps,
                _pad: 0,
            };
            encode_batch_rmsnorm(
                &encoder,
                &psos.rmsnorm_batch_pso,
                &scratch.hidden_buf,
                &self.final_norm,
                &scratch.normed_buf,
                &norm_params,
                last_chunk_len,
            );

            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = end_pos;

            let row_start = (last_chunk_len - 1) * hidden_dim;
            // SAFETY: `scratch.normed_buf` is `MTLStorageModeShared` holding at least
            // `last_chunk_len * hidden_dim` f32 elements and GPU command buffer has completed.
            let slice = unsafe {
                core::slice::from_raw_parts(
                    scratch.normed_buf.contents().as_ptr().cast::<f32>(),
                    last_chunk_len * hidden_dim,
                )
            };
            Ok(slice[row_start..row_start + hidden_dim].to_vec())
        }

        /// Evaluates summed target token log-probability for positions
        /// `response_start_pos .. (token_ids.len() - 1)` using Metal GPU prefill + batched
        /// Metal GPU logits (zero CPU transformer forward or matmul).
        pub fn score_sequence_logprob(
            &mut self,
            token_ids: &[u32],
            response_start_pos: usize,
        ) -> CoreResult<f64> {
            if token_ids.len() < 2 {
                return Ok(0.0);
            }
            let seq_len = token_ids.len();
            if seq_len > self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "score_sequence_logprob exceeds ResidentTransformerSpec.max_seq_len",
                ));
            }
            let start_pos = response_start_pos.min(seq_len - 2);
            let eval_end = seq_len - 1;
            if start_pos >= eval_end {
                return Ok(0.0);
            }
            self.reset_kv();
            if start_pos > 0 {
                self.prefill_tokens(&token_ids[..start_pos], 0)?;
            }
            let eval_tokens = &token_ids[start_pos..eval_end];
            let vocab = self.spec.vocab_size;
            let mut total_lp = 0.0_f64;
            let mut offset = 0usize;
            while offset < eval_tokens.len() {
                let tile = (eval_tokens.len() - offset).min(8);
                let batch_logits = self
                    .step_batch_logits(&eval_tokens[offset..offset + tile], start_pos + offset)?;
                for r in 0..tile {
                    let tgt = token_ids[start_pos + offset + r + 1] as usize;
                    if tgt >= vocab {
                        continue;
                    }
                    let row = &batch_logits[r * vocab..(r + 1) * vocab];
                    let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum_e: f64 = row
                        .iter()
                        .map(|&v| (f64::from(v) - f64::from(max_l)).exp())
                        .sum();
                    let lse = f64::from(max_l) + sum_e.max(1e-30).ln();
                    total_lp += f64::from(row[tgt]) - lse;
                }
                offset += tile;
            }
            Ok(total_lp)
        }

        pub(crate) fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> CoreResult<()> {
            if needed_tokens <= self.kv_capacity {
                return Ok(());
            }
            let new_cap = crate::metal_resident_1m::next_growing_kv_capacity(
                self.kv_capacity,
                needed_tokens,
                self.spec.max_seq_len,
            )?;
            let kv_dim = self.spec.kv_dim();
            let kv_elem_bytes = match self.options.kv_format {
                ResidentKvFormat::Fp16 => core::mem::size_of::<u16>(),
                ResidentKvFormat::Int8 => core::mem::size_of::<i8>(),
            };
            let old_kv_bytes = self
                .kv_capacity
                .saturating_mul(kv_dim)
                .saturating_mul(kv_elem_bytes);
            let new_kv_bytes = new_cap.saturating_mul(kv_dim).saturating_mul(kv_elem_bytes);
            let old_sc_bytes = self
                .kv_capacity
                .saturating_mul(self.spec.num_kv_heads)
                .saturating_mul(2);
            let new_sc_bytes = new_cap
                .saturating_mul(self.spec.num_kv_heads)
                .saturating_mul(2);
            for layer in &mut self.layers {
                let nk = alloc_shared_buffer(&self.device, new_kv_bytes)?;
                let nv = alloc_shared_buffer(&self.device, new_kv_bytes)?;
                if old_kv_bytes > 0 {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            layer.k_cache.contents().as_ptr().cast::<u8>(),
                            nk.contents().as_ptr().cast::<u8>(),
                            old_kv_bytes,
                        );
                        core::ptr::copy_nonoverlapping(
                            layer.v_cache.contents().as_ptr().cast::<u8>(),
                            nv.contents().as_ptr().cast::<u8>(),
                            old_kv_bytes,
                        );
                    }
                }
                layer.k_cache = nk;
                layer.v_cache = nv;
                if let (Some(ok_s), Some(ov_s)) = (&layer.k_scales, &layer.v_scales) {
                    let nks = alloc_shared_buffer(&self.device, new_sc_bytes)?;
                    let nvs = alloc_shared_buffer(&self.device, new_sc_bytes)?;
                    if old_sc_bytes > 0 {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                ok_s.contents().as_ptr().cast::<u8>(),
                                nks.contents().as_ptr().cast::<u8>(),
                                old_sc_bytes,
                            );
                            core::ptr::copy_nonoverlapping(
                                ov_s.contents().as_ptr().cast::<u8>(),
                                nvs.contents().as_ptr().cast::<u8>(),
                                old_sc_bytes,
                            );
                        }
                    }
                    layer.k_scales = Some(nks);
                    layer.v_scales = Some(nvs);
                }
            }
            self.kv_capacity = new_cap;
            Ok(())
        }

        /// Returns the currently allocated physical KV capacity in tokens (grows dynamically up to 1M).
        #[must_use]
        pub const fn kv_capacity(&self) -> usize {
            self.kv_capacity
        }

        fn prefill_tokens_sequential(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
            end_pos: usize,
        ) -> CoreResult<()> {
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
                self.encode_single_token_step(&encoder, token_id, pos, None, false)?;
            }

            // SAFETY: Ends the single compute command encoder for this prefill command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = end_pos;
            Ok(())
        }

        fn encode_batched_prefill_chunk(
            &self,
            encoder: &AnyObject,
            psos: &PrefillPipelines,
            scratch: &PrefillScratchBuffers,
            chunk_tokens: &[u32],
            chunk_start_pos: usize,
        ) -> CoreResult<()> {
            let batch = chunk_tokens.len();
            let hidden_dim = self.spec.hidden_dim;
            let q_dim = self.spec.q_dim();
            let kv_dim = self.spec.kv_dim();
            let ffn_dim = self.spec.ffn_dim;
            let half_dim = self.spec.head_dim / 2;
            let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;
            let precision = self.options.weight_precision;

            // 1. Batched FP16 token embedding lookup -> scratch.hidden_buf [batch, hidden_dim]
            let mut token_arr = [0u32; PREFILL_CHUNK_SIZE];
            token_arr[..batch].copy_from_slice(chunk_tokens);
            let embed_params = BatchEmbedParams {
                batch: batch as u32,
                hidden_dim: hidden_dim as u32,
                vocab_size: self.spec.vocab_size as u32,
                _pad: 0,
                token_ids: token_arr,
            };
            let embed_tg_x = hidden_dim.clamp(1, 256);
            let embed_grid = MtlSize {
                width: hidden_dim.div_ceil(embed_tg_x),
                height: batch,
                depth: 1,
            };
            let embed_tg = MtlSize {
                width: embed_tg_x,
                height: 1,
                depth: 1,
            };
            // SAFETY: Active encoder, valid PSO, resident embed table, and scratch buffer.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*psos.embed_batch_pso];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.embed_table,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*scratch.hidden_buf,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&embed_params).cast::<c_void>(),
                    length: core::mem::size_of::<BatchEmbedParams>(),
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    dispatchThreadgroups: embed_grid,
                    threadsPerThreadgroup: embed_tg
                ];
            }

            let norm_params = BatchRmsNormParams {
                batch: batch as u32,
                hidden: hidden_dim as u32,
                eps: self.spec.rms_eps,
                _pad: 0,
            };
            let rope_params = BatchRopeKvParams {
                start_pos: chunk_start_pos as u32,
                batch: batch as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                head_dim: self.spec.head_dim as u32,
                q_dim: q_dim as u32,
                kv_dim: kv_dim as u32,
                _pad: 0,
            };
            let gqa_params = BatchGqaCausalParams {
                start_pos: chunk_start_pos as u32,
                batch: batch as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                gqa_ratio,
                head_dim: self.spec.head_dim as u32,
                q_dim: q_dim as u32,
                kv_dim: kv_dim as u32,
            };
            let swiglu_total = batch * ffn_dim;
            let swiglu_params = BatchSwiGluParams {
                total_elems: swiglu_total as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let rope_tg_x = half_dim.clamp(1, 32);
            let rope_tg_y = self.spec.num_q_heads.clamp(1, 8);
            let rope_f16_grid = MtlSize {
                width: half_dim.div_ceil(rope_tg_x),
                height: self.spec.num_q_heads.div_ceil(rope_tg_y),
                depth: batch,
            };
            let rope_f16_tg = MtlSize {
                width: rope_tg_x,
                height: rope_tg_y,
                depth: 1,
            };
            let rope_int8_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: batch,
                depth: 1,
            };
            let rope_int8_tg = MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let gqa_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: batch,
                depth: 1,
            };
            let gqa_tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let swiglu_tg_x = swiglu_total.clamp(1, 256);
            let swiglu_grid = MtlSize {
                width: swiglu_total.div_ceil(swiglu_tg_x),
                height: 1,
                depth: 1,
            };
            let swiglu_tg = MtlSize {
                width: swiglu_tg_x,
                height: 1,
                depth: 1,
            };

            // 2. Encode every Transformer layer using batched GEMM + batched causal GQA.
            for layer in &self.layers {
                encode_batch_rmsnorm(
                    encoder,
                    &psos.rmsnorm_batch_pso,
                    &scratch.hidden_buf,
                    &layer.attn_norm,
                    &scratch.normed_buf,
                    &norm_params,
                    batch,
                );

                encode_batch_gemm_bias(
                    encoder,
                    psos,
                    precision,
                    &scratch.normed_buf,
                    &layer.q_w,
                    layer.q_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &scratch.q_buf,
                    batch,
                    hidden_dim,
                    q_dim,
                    layer.q_bias.is_some(),
                );
                encode_batch_gemm_bias(
                    encoder,
                    psos,
                    precision,
                    &scratch.normed_buf,
                    &layer.k_w,
                    layer.k_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &scratch.k_buf,
                    batch,
                    hidden_dim,
                    kv_dim,
                    layer.k_bias.is_some(),
                );
                encode_batch_gemm_bias(
                    encoder,
                    psos,
                    precision,
                    &scratch.normed_buf,
                    &layer.v_w,
                    layer.v_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &scratch.v_buf,
                    batch,
                    hidden_dim,
                    kv_dim,
                    layer.v_bias.is_some(),
                );

                match self.options.kv_format {
                    ResidentKvFormat::Fp16 => {
                        // SAFETY: Valid encoder, PSOs, resident KV buffers, and parameter pointers.
                        unsafe {
                            let _: () = msg_send![
                                encoder,
                                setComputePipelineState: &*psos.rope_kv_f16_batch_pso
                            ];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<BatchRopeKvParams>(),
                                atIndex: 6_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_f16_grid,
                                threadsPerThreadgroup: rope_f16_tg
                            ];

                            let _: () = msg_send![
                                encoder,
                                setComputePipelineState: &*psos.gqa_causal_f16_batch_pso
                            ];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.attn_out_buf, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                                length: core::mem::size_of::<BatchGqaCausalParams>(),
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
                        // SAFETY: Valid encoder, PSOs, resident INT8 KV buffers, and parameter pointers.
                        unsafe {
                            let _: () = msg_send![
                                encoder,
                                setComputePipelineState: &*psos.rope_kv_int8_batch_pso
                            ];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 6_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 7_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<BatchRopeKvParams>(),
                                atIndex: 8_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_int8_grid,
                                threadsPerThreadgroup: rope_int8_tg
                            ];

                            let _: () = msg_send![
                                encoder,
                                setComputePipelineState: &*psos.gqa_causal_int8_batch_pso
                            ];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*scratch.attn_out_buf, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                                length: core::mem::size_of::<BatchGqaCausalParams>(),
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

                // Fused O_proj + residual add
                encode_batch_gemm_add_res(
                    encoder,
                    psos,
                    precision,
                    &scratch.attn_out_buf,
                    &layer.o_w,
                    &scratch.hidden_buf,
                    batch,
                    q_dim,
                    hidden_dim,
                );

                // Pre-FFN RMSNorm
                encode_batch_rmsnorm(
                    encoder,
                    &psos.rmsnorm_batch_pso,
                    &scratch.hidden_buf,
                    &layer.ffn_norm,
                    &scratch.normed_buf,
                    &norm_params,
                    batch,
                );

                // FFN gate and up projections
                encode_batch_gemm_bias(
                    encoder,
                    psos,
                    precision,
                    &scratch.normed_buf,
                    &layer.gate_w,
                    &self.dummy_bias,
                    &scratch.gate_buf,
                    batch,
                    hidden_dim,
                    ffn_dim,
                    false,
                );
                encode_batch_gemm_bias(
                    encoder,
                    psos,
                    precision,
                    &scratch.normed_buf,
                    &layer.up_w,
                    &self.dummy_bias,
                    &scratch.up_buf,
                    batch,
                    hidden_dim,
                    ffn_dim,
                    false,
                );

                // Batched in-place SwiGLU
                // SAFETY: Valid encoder, PSO, scratch buffers, and parameter pointer.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*psos.swiglu_batch_pso];
                    let _: () = msg_send![encoder, setBuffer: &*scratch.gate_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*scratch.up_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&swiglu_params).cast::<c_void>(),
                        length: core::mem::size_of::<BatchSwiGluParams>(),
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: swiglu_grid,
                        threadsPerThreadgroup: swiglu_tg
                    ];
                }

                // Fused down_proj + residual add
                encode_batch_gemm_add_res(
                    encoder,
                    psos,
                    precision,
                    &scratch.gate_buf,
                    &layer.down_w,
                    &scratch.hidden_buf,
                    batch,
                    ffn_dim,
                    hidden_dim,
                );
            }

            Ok(())
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use crate::metal_resident::MetalResidentDecodeSession;

    impl MetalResidentDecodeSession {
        /// Encodes prompt tokens into the GPU KV cache in a single command buffer.
        pub fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
            let _ = (token_ids, start_pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        /// Runs a single-pass Metal GPU-resident forward pass and returns the final-norm hidden vector.
        pub fn prefill_final_norm_hidden(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            let _ = (token_ids, start_pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        /// Scores response log-probabilities on Metal GPU.
        pub fn score_sequence_logprob(
            &mut self,
            token_ids: &[u32],
            response_start_pos: usize,
        ) -> CoreResult<f64> {
            let _ = (token_ids, response_start_pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use crate::metal_resident::{
        MetalResidentDecodeSession, ResidentLayerWeightsRef, ResidentTransformerSpec,
    };
    use crate::metal_resident_quant::{
        ResidentKvFormat, ResidentSessionOptions, ResidentWeightPrecision,
    };

    struct SyntheticModel {
        spec: ResidentTransformerSpec,
        embed_table: Vec<f32>,
        attn_norms: Vec<Vec<f32>>,
        q_ws: Vec<Vec<f32>>,
        k_ws: Vec<Vec<f32>>,
        v_ws: Vec<Vec<f32>>,
        o_ws: Vec<Vec<f32>>,
        q_biases: Vec<Vec<f32>>,
        k_biases: Vec<Vec<f32>>,
        v_biases: Vec<Vec<f32>>,
        ffn_norms: Vec<Vec<f32>>,
        gate_ws: Vec<Vec<f32>>,
        up_ws: Vec<Vec<f32>>,
        down_ws: Vec<Vec<f32>>,
        final_norm: Vec<f32>,
        lm_head_w: Vec<f32>,
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(131)) + 17) % 97)
                    as f32
                    - 48.0;
                x * scale
            })
            .collect()
    }

    fn build_synthetic_model(max_seq_len: usize) -> SyntheticModel {
        let spec = ResidentTransformerSpec {
            vocab_size: 48,
            hidden_dim: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            ffn_dim: 96,
            max_seq_len,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();

        let embed_table = det_vec(spec.vocab_size * spec.hidden_dim, 1, 0.015);
        let final_norm = vec![1.0_f32; spec.hidden_dim];
        let lm_head_w = det_vec(spec.hidden_dim * spec.vocab_size, 2, 0.015);

        let mut attn_norms = Vec::with_capacity(spec.num_layers);
        let mut q_ws = Vec::with_capacity(spec.num_layers);
        let mut k_ws = Vec::with_capacity(spec.num_layers);
        let mut v_ws = Vec::with_capacity(spec.num_layers);
        let mut o_ws = Vec::with_capacity(spec.num_layers);
        let mut q_biases = Vec::with_capacity(spec.num_layers);
        let mut k_biases = Vec::with_capacity(spec.num_layers);
        let mut v_biases = Vec::with_capacity(spec.num_layers);
        let mut ffn_norms = Vec::with_capacity(spec.num_layers);
        let mut gate_ws = Vec::with_capacity(spec.num_layers);
        let mut up_ws = Vec::with_capacity(spec.num_layers);
        let mut down_ws = Vec::with_capacity(spec.num_layers);

        for l in 0..spec.num_layers {
            let s = 10 + l * 20;
            attn_norms.push(vec![1.0_f32; spec.hidden_dim]);
            q_ws.push(det_vec(spec.hidden_dim * q_dim, s + 1, 0.012));
            k_ws.push(det_vec(spec.hidden_dim * kv_dim, s + 2, 0.012));
            v_ws.push(det_vec(spec.hidden_dim * kv_dim, s + 3, 0.012));
            o_ws.push(det_vec(q_dim * spec.hidden_dim, s + 4, 0.012));
            q_biases.push(det_vec(q_dim, s + 5, 0.005));
            k_biases.push(det_vec(kv_dim, s + 6, 0.005));
            v_biases.push(det_vec(kv_dim, s + 7, 0.005));
            ffn_norms.push(vec![1.0_f32; spec.hidden_dim]);
            gate_ws.push(det_vec(spec.hidden_dim * spec.ffn_dim, s + 8, 0.012));
            up_ws.push(det_vec(spec.hidden_dim * spec.ffn_dim, s + 9, 0.012));
            down_ws.push(det_vec(spec.ffn_dim * spec.hidden_dim, s + 10, 0.012));
        }

        SyntheticModel {
            spec,
            embed_table,
            attn_norms,
            q_ws,
            k_ws,
            v_ws,
            o_ws,
            q_biases,
            k_biases,
            v_biases,
            ffn_norms,
            gate_ws,
            up_ws,
            down_ws,
            final_norm,
            lm_head_w,
        }
    }

    impl SyntheticModel {
        fn build_session(&self, options: ResidentSessionOptions) -> MetalResidentDecodeSession {
            let layer_refs: Vec<ResidentLayerWeightsRef<'_>> = (0..self.spec.num_layers)
                .map(|l| ResidentLayerWeightsRef {
                    attn_norm: &self.attn_norms[l],
                    q_w: &self.q_ws[l],
                    k_w: &self.k_ws[l],
                    v_w: &self.v_ws[l],
                    o_w: &self.o_ws[l],
                    q_bias: Some(&self.q_biases[l]),
                    k_bias: Some(&self.k_biases[l]),
                    v_bias: Some(&self.v_biases[l]),
                    ffn_norm: &self.ffn_norms[l],
                    gate_w: &self.gate_ws[l],
                    up_w: &self.up_ws[l],
                    down_w: &self.down_ws[l],
                })
                .collect();
            MetalResidentDecodeSession::new_with_options(
                self.spec.clone(),
                &self.embed_table,
                &layer_refs,
                &self.final_norm,
                &self.lm_head_w,
                options,
            )
            .unwrap()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn verify_batched_prefill_vs_sequential(
        options: ResidentSessionOptions,
        prefill_tokens: &[u32],
        frontier_token: u32,
        followup_token: u32,
        max_tol: f32,
    ) {
        let model = build_synthetic_model(prefill_tokens.len() + 8);
        let mut seq_session = model.build_session(options);
        let mut batch_session = model.build_session(options);

        for (pos, &tok) in prefill_tokens.iter().enumerate() {
            let _ = seq_session.step_token_logits(tok, pos).unwrap();
        }
        let seq_frontier = seq_session
            .step_token_logits(frontier_token, prefill_tokens.len())
            .unwrap();
        let seq_followup = seq_session
            .step_token_logits(followup_token, prefill_tokens.len() + 1)
            .unwrap();

        batch_session.prefill_tokens(prefill_tokens, 0).unwrap();
        assert_eq!(batch_session.current_pos(), prefill_tokens.len());
        let batch_frontier = batch_session
            .step_token_logits(frontier_token, prefill_tokens.len())
            .unwrap();
        let batch_followup = batch_session
            .step_token_logits(followup_token, prefill_tokens.len() + 1)
            .unwrap();

        let frontier_diff = max_abs_diff(&seq_frontier, &batch_frontier);
        let followup_diff = max_abs_diff(&seq_followup, &batch_followup);
        assert!(
            frontier_diff < max_tol,
            "batched prefill frontier logits diverged: max_abs_diff={frontier_diff} (tol={max_tol})"
        );
        assert!(
            followup_diff < max_tol,
            "batched prefill followup logits diverged: max_abs_diff={followup_diff} (tol={max_tol})"
        );
    }

    #[test]
    fn batched_prefill_fp16_8_tokens_matches_sequential_step_token_logits() {
        let prompt: [u32; 8] = [3, 11, 7, 29, 0, 41, 15, 22];
        verify_batched_prefill_vs_sequential(
            ResidentSessionOptions {
                weight_precision: ResidentWeightPrecision::Fp16,
                kv_format: ResidentKvFormat::Fp16,
            },
            &prompt,
            19,
            5,
            3e-2,
        );
    }

    #[test]
    fn batched_prefill_q4_0_8_tokens_matches_sequential_step_token_logits() {
        let prompt: [u32; 8] = [4, 17, 2, 33, 9, 45, 12, 27];
        verify_batched_prefill_vs_sequential(
            ResidentSessionOptions {
                weight_precision: ResidentWeightPrecision::Q4_0,
                kv_format: ResidentKvFormat::Fp16,
            },
            &prompt,
            21,
            8,
            3e-2,
        );
    }

    #[test]
    fn batched_prefill_q4_0_int8kv_multi_chunk_matches_sequential_step_token_logits() {
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 48).collect();
        verify_batched_prefill_vs_sequential(
            ResidentSessionOptions {
                weight_precision: ResidentWeightPrecision::Q4_0,
                kv_format: ResidentKvFormat::Int8,
            },
            &prompt,
            31,
            14,
            3e-2,
        );
    }

    #[test]
    fn batched_prefill_nonzero_start_pos_matches_sequential() {
        let model = build_synthetic_model(32);
        let options = ResidentSessionOptions {
            weight_precision: ResidentWeightPrecision::Fp16,
            kv_format: ResidentKvFormat::Int8,
        };
        let mut seq_session = model.build_session(options);
        let mut batch_session = model.build_session(options);

        let prefix = [1u32, 6u32];
        let turn2 = [8u32, 13, 25, 39, 4, 18, 27, 42];
        let frontier = 10u32;

        for (pos, &tok) in prefix.iter().enumerate() {
            let _ = seq_session.step_token_logits(tok, pos).unwrap();
            let _ = batch_session.step_token_logits(tok, pos).unwrap();
        }
        for (i, &tok) in turn2.iter().enumerate() {
            let _ = seq_session
                .step_token_logits(tok, prefix.len() + i)
                .unwrap();
        }
        let seq_logits = seq_session
            .step_token_logits(frontier, prefix.len() + turn2.len())
            .unwrap();

        batch_session.prefill_tokens(&turn2, prefix.len()).unwrap();
        assert_eq!(batch_session.current_pos(), prefix.len() + turn2.len());
        let batch_logits = batch_session
            .step_token_logits(frontier, prefix.len() + turn2.len())
            .unwrap();

        let diff = max_abs_diff(&seq_logits, &batch_logits);
        assert!(
            diff < 3e-2,
            "nonzero start_pos batched prefill diverged: max_abs_diff={diff}"
        );
    }

    #[test]
    fn metal_prefill_final_norm_hidden_and_score_sequence_logprob_match_step_logits() {
        let model = build_synthetic_model(32);
        let options = ResidentSessionOptions {
            weight_precision: ResidentWeightPrecision::Fp16,
            kv_format: ResidentKvFormat::Fp16,
        };
        let mut ref_sess = model.build_session(options);
        let mut fast_sess = model.build_session(options);

        let tokens = [3u32, 11, 7, 19, 25, 4, 15, 29];
        let mut ref_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            ref_logits = ref_sess.step_token_logits(tok, pos).unwrap();
        }

        // 1. Single-pass GPU hidden tap (skip_lm_head) projected through lm_head must match step_token_logits
        let hidden = fast_sess.prefill_final_norm_hidden(&tokens, 0).unwrap();
        assert_eq!(hidden.len(), model.spec.hidden_dim);
        assert!(hidden.iter().all(|v| v.is_finite()));
        let h_dim = model.spec.hidden_dim;
        let vocab = model.spec.vocab_size;
        let mut proj_logits = vec![0.0_f32; vocab];
        for v in 0..vocab {
            let mut dot = 0.0_f32;
            for j in 0..h_dim {
                dot += hidden[j] * model.lm_head_w[j * vocab + v];
            }
            proj_logits[v] = dot;
        }
        let h_diff = max_abs_diff(&ref_logits, &proj_logits);
        assert!(
            h_diff < 3e-2,
            "prefill_final_norm_hidden projected logits diverged: max_abs_diff={h_diff}"
        );

        // 2. GPU score_sequence_logprob must match sequential log-softmax across response positions
        let start_pos = 3;
        ref_sess.reset_kv();
        let mut expected_lp = 0.0_f64;
        for pos in 0..(tokens.len() - 1) {
            let logits = ref_sess.step_token_logits(tokens[pos], pos).unwrap();
            if pos >= start_pos {
                let tgt = tokens[pos + 1] as usize;
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f64 = logits
                    .iter()
                    .map(|&v| (f64::from(v) - f64::from(max_l)).exp())
                    .sum();
                expected_lp += f64::from(logits[tgt]) - (f64::from(max_l) + sum_e.ln());
            }
        }
        let gpu_lp = fast_sess
            .score_sequence_logprob(&tokens, start_pos)
            .unwrap();
        assert!(
            (gpu_lp - expected_lp).abs() < 5e-2,
            "score_sequence_logprob mismatch: gpu={gpu_lp} expected={expected_lp}"
        );
    }
}
