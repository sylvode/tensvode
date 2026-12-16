//! Single-`MTLCommandBuffer` GPU-resident Qwen4 inference session on Apple Silicon Metal.

use crate::metal_qwen4_resident_types::validate_upload;
pub use crate::metal_qwen4_resident_types::*;

#[path = "metal_qwen35_dense.rs"]
pub(crate) mod metal_qwen35_dense;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_kv_quant_msl::MSL_QWEN4_KV_QUANT_AND_FUSED_SOURCE;
    use crate::metal_qwen4_kv_sparse_wire::KvStorageMode;
    use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
    use crate::metal_qwen4_q4_msl::MSL_QWEN4_Q4_KERNELS;
    use crate::metal_qwen4_resident_msl::{MSL_QWEN4_ARCH_KERNELS, MSL_QWEN4_QUANT_KERNELS};

    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aBatchLoadParams, Q4aDeltaNetParams, Q4aGqaParams, Q4aHcParams, Q4aHcScaleParams,
        Q4aPleConvParams, Q4aRouterParams, Q4aVecParams, Q4rGemvHcParams, Q4rGemvParams,
        Q4rHcDownSiluParams, Q4rHcUpMixParams, Q4rMoeDownParams, Q4rMoeGateUpParams,
        Q4rShexpDownHcParams,
    };

    #[allow(dead_code)]
    const _KEEP_SHEXP_DOWN_HC_PARAMS: Q4rShexpDownHcParams = Q4rShexpDownHcParams {
        in_dim: 0,
        out_dim: 0,
        blocks_per_row: 0,
        hc_count: 0,
        top_k: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    use super::{
        Qwen4AttnUpload, Qwen4ExpertTensorSpec, Qwen4HcUpload, Qwen4ModelUpload, Qwen4PleUpload,
        Qwen4QuantKind, Qwen4QuantMatrixSpec, Qwen4ResidentConfig, validate_upload,
    };

    pub(crate) type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    pub(crate) type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    #[derive(Clone)]
    pub(crate) struct QuantPsoTable {
        pub(crate) f32: MtlPso,
        pub(crate) q8_0: MtlPso,
        pub(crate) q4_k: MtlPso,
        pub(crate) q5_k: MtlPso,
        pub(crate) q6_k: MtlPso,
        pub(crate) iq4_xs: MtlPso,
        pub(crate) q3_k: MtlPso,
        pub(crate) q2_k: MtlPso,
    }

    impl QuantPsoTable {
        pub(crate) fn load(
            device: &ProtocolObject<dyn MTLDevice>,
            lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>,
            prefix: &str,
        ) -> Result<Self, String> {
            let p = |suffix: &str| {
                pipeline_from_library(device, lib, &format!("{prefix}_{suffix}"))
                    .map_err(|e| format!("compile PSO {prefix}_{suffix}: {e}"))
            };
            Ok(Self {
                f32: p("f32")?,
                q8_0: p("q8_0")?,
                q4_k: p("q4_k")?,
                q5_k: p("q5_k")?,
                q6_k: p("q6_k")?,
                iq4_xs: p("iq4_xs")?,
                q3_k: p("q3_k")?,
                q2_k: p("q2_k")?,
            })
        }

        pub(crate) fn get(
            &self,
            kind: Qwen4QuantKind,
        ) -> &ProtocolObject<dyn MTLComputePipelineState> {
            match kind {
                Qwen4QuantKind::F32 => &self.f32,
                Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 => &self.q8_0,
                Qwen4QuantKind::Q4K => &self.q4_k,
                Qwen4QuantKind::Q5K => &self.q5_k,
                Qwen4QuantKind::Q6K => &self.q6_k,
                Qwen4QuantKind::Iq4Xs => &self.iq4_xs,
                Qwen4QuantKind::Q3K => &self.q3_k,
                Qwen4QuantKind::Q2K => &self.q2_k,
            }
        }
    }

    #[derive(Clone)]
    pub(crate) struct Qwen4Pipelines {
        pub(crate) gemv: QuantPsoTable,
        pub(crate) gemv_q4_0: MtlPso,
        pub(crate) shexp_gate_up_q8_0: MtlPso,
        pub(crate) shexp_gate_up_q4_0: MtlPso,
        pub(crate) hc_down_silu_q8_0: MtlPso,
        pub(crate) hc_down_silu_q4_0: MtlPso,
        pub(crate) hc_up_mix_q8_0: MtlPso,
        pub(crate) hc_up_mix_q4_0: MtlPso,
        pub(crate) gemv_q8_0_hc_combine: MtlPso,
        pub(crate) gemv_q4_0_hc_combine: MtlPso,
        #[allow(dead_code)]
        pub(crate) shexp_down_ffn_combine_q8_0: MtlPso,
        #[allow(dead_code)]
        pub(crate) shexp_down_ffn_combine_q4_0: MtlPso,
        pub(crate) moe_gate_up: QuantPsoTable,
        pub(crate) moe_proj: QuantPsoTable,
        pub(crate) moe_down: QuantPsoTable,
        pub(crate) broadcast_hc: MtlPso,
        pub(crate) load_batch_token: MtlPso,
        pub(crate) hc_grouped_rmsnorm: MtlPso,
        pub(crate) hc_scale_silu: MtlPso,
        pub(crate) hc_mix_reduce: MtlPso,
        pub(crate) hc_combine_add: MtlPso,
        pub(crate) ple_gate_and_norm: MtlPso,
        pub(crate) ple_dilated_conv_add: MtlPso,
        pub(crate) deltanet_conv1d_silu: MtlPso,
        pub(crate) deltanet_fused_step: MtlPso,
        pub(crate) gqa_qknorm_rope_kv: MtlPso,
        pub(crate) gqa_decode_attn: MtlPso,
        pub(crate) gqa_splitkv_stage1: MtlPso,
        pub(crate) gqa_splitkv_grouped_stage1: MtlPso,
        pub(crate) gqa_splitkv_reduce: MtlPso,
        pub(crate) moe_router_topk: MtlPso,
        pub(crate) swiglu_mul: MtlPso,
        pub(crate) shexp_gated_add: MtlPso,
        pub(crate) argmax_stage1: MtlPso,
        pub(crate) argmax_stage2: MtlPso,
    }

    pub(crate) struct GpuQuantMatrix {
        pub(crate) buf: MtlBuf,
        pub(crate) rows: usize,
        pub(crate) cols: usize,
        pub(crate) kind: Qwen4QuantKind,
    }

    pub(crate) struct GpuExpertSlab {
        pub(crate) buf: MtlBuf,
        pub(crate) rows: usize,
        pub(crate) cols: usize,
        pub(crate) kind: Qwen4QuantKind,
    }

    pub(crate) struct GpuHcWeights {
        pub(crate) norm: MtlBuf,
        pub(crate) down_inject: GpuQuantMatrix,
        pub(crate) up: GpuQuantMatrix,
    }

    pub(crate) struct GpuPleLayer {
        pub(crate) key: MtlBuf,
        pub(crate) value: MtlBuf,
        pub(crate) norm_key: MtlBuf,
        pub(crate) norm_query: MtlBuf,
        pub(crate) norm_conv: MtlBuf,
        pub(crate) conv1d: MtlBuf,
        pub(crate) conv_hist: MtlBuf,
        pub(crate) conv_hist_bytes: usize,
        pub(crate) in_dim: usize,
    }

    pub(crate) struct GpuDeltaNetLayer {
        pub(crate) qkv_gate: GpuQuantMatrix,
        pub(crate) beta_alpha: GpuQuantMatrix,
        pub(crate) conv1d: MtlBuf,
        pub(crate) ssm_a: MtlBuf,
        pub(crate) dt_bias: MtlBuf,
        pub(crate) ssm_norm: MtlBuf,
        pub(crate) ssm_out: GpuQuantMatrix,
        pub(crate) conv_hist: MtlBuf,
        pub(crate) conv_hist_bytes: usize,
        pub(crate) state: MtlBuf,
        pub(crate) state_bytes: usize,
    }

    pub(crate) struct ResidentQuantKvPsos {
        pub(crate) store_kv: MtlPso,
        pub(crate) decode_attn: MtlPso,
    }

    pub(crate) struct GpuFullAttnLayer {
        pub(crate) wq: GpuQuantMatrix,
        pub(crate) wk: GpuQuantMatrix,
        pub(crate) wv: GpuQuantMatrix,
        pub(crate) wo: GpuQuantMatrix,
        pub(crate) q_norm: MtlBuf,
        pub(crate) k_norm: MtlBuf,
        pub(crate) k_cache: MtlBuf,
        pub(crate) v_cache: MtlBuf,
        pub(crate) k_scales: Option<MtlBuf>,
        pub(crate) v_scales: Option<MtlBuf>,
        pub(crate) kv_cache_bytes: usize,
        pub(crate) kv_scales_bytes: usize,
        pub(crate) fused_q_gate: bool,
    }

    pub(crate) enum GpuAttnLayer {
        DeltaNet(GpuDeltaNetLayer),
        FullAttn(GpuFullAttnLayer),
    }

    pub(crate) struct GpuMoeLayer {
        pub(crate) router_w: MtlBuf,
        pub(crate) shexp_gate_inp: MtlBuf,
        pub(crate) gate_exps: GpuExpertSlab,
        pub(crate) up_exps: GpuExpertSlab,
        pub(crate) down_exps: GpuExpertSlab,
        pub(crate) shexp_gate: GpuQuantMatrix,
        pub(crate) shexp_up: GpuQuantMatrix,
        pub(crate) shexp_down: GpuQuantMatrix,
    }

    pub(crate) struct GpuLayer {
        pub(crate) hc_attn: GpuHcWeights,
        pub(crate) ple: Option<GpuPleLayer>,
        pub(crate) attn: GpuAttnLayer,
        pub(crate) hc_ffn: GpuHcWeights,
        pub(crate) moe: GpuMoeLayer,
    }

    pub(crate) struct Qwen4ScratchBuffers {
        pub(crate) token_embd: MtlBuf,
        pub(crate) ple_emb: MtlBuf,
        pub(crate) res_hc: MtlBuf,
        pub(crate) hc_xn: MtlBuf,
        pub(crate) hc_lo_inject: MtlBuf,
        pub(crate) hc_lo_silu: MtlBuf,
        pub(crate) hc_inject: MtlBuf,
        pub(crate) hc_gate: MtlBuf,
        pub(crate) cur: MtlBuf,
        pub(crate) block_out: MtlBuf,
        pub(crate) ple_key_out: MtlBuf,
        pub(crate) ple_val_out: MtlBuf,
        pub(crate) ple_gated: MtlBuf,
        pub(crate) ple_normed: MtlBuf,
        pub(crate) dn_qkv_z: MtlBuf,
        pub(crate) dn_qkv_conv: MtlBuf,
        pub(crate) dn_ba: MtlBuf,
        pub(crate) dn_out: MtlBuf,
        pub(crate) gqa_q_full: MtlBuf,
        pub(crate) gqa_k_cur: MtlBuf,
        pub(crate) gqa_v_cur: MtlBuf,
        pub(crate) gqa_q_rot: MtlBuf,
        pub(crate) gqa_q_gate: MtlBuf,
        pub(crate) gqa_ctx: MtlBuf,
        pub(crate) gqa_split_m: MtlBuf,
        pub(crate) gqa_split_l: MtlBuf,
        pub(crate) gqa_split_o: MtlBuf,
        pub(crate) moe_router_logits: MtlBuf,
        pub(crate) moe_top_ids: MtlBuf,
        pub(crate) moe_top_weights: MtlBuf,
        pub(crate) moe_hidden: MtlBuf,
        pub(crate) moe_up_tmp: MtlBuf,
        pub(crate) shexp_gate_out: MtlBuf,
        pub(crate) shexp_up_out: MtlBuf,
        pub(crate) shexp_hidden: MtlBuf,
        pub(crate) shexp_out: MtlBuf,
        pub(crate) logits: MtlBuf,
        pub(crate) argmax_s1_vals: MtlBuf,
        pub(crate) argmax_s1_idxs: MtlBuf,
        pub(crate) argmax_out: MtlBuf,
    }

    pub(crate) fn alloc_zeroed_buf(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
    ) -> Result<MtlBuf, String> {
        let alloc_len = bytes.max(16);
        let buf = alloc_shared_buffer(device, alloc_len).map_err(|e| format!("alloc buf: {e}"))?;
        zero_shared_buffer(&buf, alloc_len);
        Ok(buf)
    }

    pub(crate) fn zero_shared_buffer(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) {
        if bytes == 0 {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer of at least `bytes` length.
        unsafe {
            let ptr = buf.contents().as_ptr().cast::<u8>();
            core::ptr::write_bytes(ptr, 0, bytes);
        }
    }

    pub(crate) fn write_shared_f32_at(
        buf: &ProtocolObject<dyn MTLBuffer>,
        offset_elems: usize,
        src: &[f32],
    ) {
        if src.is_empty() {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer with capacity >= (offset_elems + src.len()) * 4.
        unsafe {
            let dst = buf.contents().as_ptr().cast::<f32>().add(offset_elems);
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }

    pub(crate) fn zero_shared_f32_at(
        buf: &ProtocolObject<dyn MTLBuffer>,
        offset_elems: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer with capacity >= (offset_elems + count) * 4.
        unsafe {
            let dst = buf.contents().as_ptr().cast::<f32>().add(offset_elems);
            core::ptr::write_bytes(dst, 0, count);
        }
    }

    pub(crate) fn mtl_sz(width: usize, height: usize) -> MtlSize {
        MtlSize {
            width,
            height,
            depth: 1,
        }
    }

    pub(crate) fn write_shared_f32(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
        if src.is_empty() {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer with capacity >= src.len() * 4.
        unsafe {
            let dst = buf.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }

    pub(crate) fn upload_matrix(
        device: &ProtocolObject<dyn MTLDevice>,
        spec: Qwen4QuantMatrixSpec,
    ) -> Result<GpuQuantMatrix, String> {
        let buf = create_shared_u8_buffer(device, &spec.raw_bytes)
            .map_err(|e| format!("upload quant matrix: {e}"))?;
        let rows = spec.rows;
        let cols = spec.cols;
        let kind = spec.kind;
        drop(spec.raw_bytes);
        Ok(GpuQuantMatrix {
            buf,
            rows,
            cols,
            kind,
        })
    }

    pub(crate) fn upload_expert_slab(
        device: &ProtocolObject<dyn MTLDevice>,
        spec: Qwen4ExpertTensorSpec,
    ) -> Result<GpuExpertSlab, String> {
        let buf = create_shared_u8_buffer(device, &spec.raw_bytes)
            .map_err(|e| format!("upload expert slab: {e}"))?;
        let rows = spec.rows;
        let cols = spec.cols;
        let kind = spec.kind;
        drop(spec.raw_bytes);
        Ok(GpuExpertSlab {
            buf,
            rows,
            cols,
            kind,
        })
    }

    pub(crate) fn upload_f32_vec(
        device: &ProtocolObject<dyn MTLDevice>,
        data: Vec<f32>,
    ) -> Result<MtlBuf, String> {
        let buf =
            create_shared_f32_buffer(device, &data).map_err(|e| format!("upload f32 vec: {e}"))?;
        drop(data);
        Ok(buf)
    }

    pub(crate) fn upload_hc(
        device: &ProtocolObject<dyn MTLDevice>,
        hc: Qwen4HcUpload,
    ) -> Result<GpuHcWeights, String> {
        Ok(GpuHcWeights {
            norm: upload_f32_vec(device, hc.norm)?,
            down_inject: upload_matrix(device, hc.down_inject)?,
            up: upload_matrix(device, hc.up)?,
        })
    }

    fn upload_ple(
        device: &ProtocolObject<dyn MTLDevice>,
        ple: Qwen4PleUpload,
        config: &Qwen4ResidentConfig,
    ) -> Result<GpuPleLayer, String> {
        let hc_dim = config.hc_count * config.hidden_size;
        let in_dim = ple.value.len() / config.hidden_size;
        let hist_steps = config.ple_conv_kernel.saturating_sub(1) * config.ple_conv_dilation.max(1);
        let conv_hist_bytes = hist_steps * hc_dim * core::mem::size_of::<f32>();
        Ok(GpuPleLayer {
            key: upload_f32_vec(device, ple.key)?,
            value: upload_f32_vec(device, ple.value)?,
            norm_key: upload_f32_vec(device, ple.norm_key)?,
            norm_query: upload_f32_vec(device, ple.norm_query)?,
            norm_conv: upload_f32_vec(device, ple.norm_conv)?,
            conv1d: upload_f32_vec(device, ple.conv1d)?,
            conv_hist: alloc_zeroed_buf(device, conv_hist_bytes)?,
            conv_hist_bytes,
            in_dim,
        })
    }

    pub(crate) fn memory_barrier(encoder: &AnyObject) {
        // SAFETY: `encoder` is an active concurrent `MTLComputeCommandEncoder`;
        // `MTLBarrierScopeBuffers` = 1 ensures buffer writes complete before dependent reads.
        unsafe {
            let _: () = msg_send![encoder, memoryBarrierWithScope: 1usize];
        }
    }

    pub(crate) fn encode_dispatch(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&ProtocolObject<dyn MTLBuffer>],
        bytes_arg: Option<(*const c_void, usize, usize)>,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: `encoder` is an active `MTLComputeCommandEncoder`, `pso` and all buffers
        // are valid Metal objects kept alive until `cmd_buf.waitUntilCompleted()`.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            for (idx, buf) in buffers.iter().enumerate() {
                let _: () = msg_send![encoder, setBuffer: *buf, offset: 0usize, atIndex: idx];
            }
            if let Some((ptr, len, idx)) = bytes_arg {
                let _: () = msg_send![encoder, setBytes: ptr, length: len, atIndex: idx];
            }
            let _: () = msg_send![encoder, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    /// Single-`MTLCommandBuffer` GPU-resident Qwen4 inference session on Apple Silicon Metal.
    pub struct MetalResidentQwen4Session {
        pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(crate) config: Qwen4ResidentConfig,
        pub(crate) ple_in_dim: usize,
        pub(crate) psos: Qwen4Pipelines,
        pub(crate) kv_mode: KvStorageMode,
        pub(crate) quant_kv_psos: Option<ResidentQuantKvPsos>,
        pub(crate) layers: Vec<GpuLayer>,
        pub(crate) output_hc: GpuHcWeights,
        pub(crate) output_weight: GpuQuantMatrix,
        pub(crate) scratch: Qwen4ScratchBuffers,
        pub(crate) batch_token_staging: Option<(MtlBuf, usize)>,
        pub(crate) batch_ple_staging: Option<(MtlBuf, usize)>,
        pub(crate) conv_step: usize,
        pub(crate) mtp: Option<crate::metal_qwen4_mtp::MtpResidentGpuState>,
        pub(crate) prefill16: Option<crate::metal_qwen4_prefill16::imp::Prefill16State>,
        pub(crate) qwen35_dense: Option<super::metal_qwen35_dense::imp::Qwen35DenseRuntime>,
    }

    // SAFETY: All Metal buffers and pipelines are owned exclusively by this session and
    // synchronized via `MTLCommandBuffer::waitUntilCompleted` on every `&mut self` step.
    unsafe impl Send for MetalResidentQwen4Session {}

    impl core::fmt::Debug for MetalResidentQwen4Session {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("MetalResidentQwen4Session")
                .field("num_layers", &self.config.num_layers)
                .field("hidden_size", &self.config.hidden_size)
                .field("vocab_size", &self.config.vocab_size)
                .field("conv_step", &self.conv_step)
                .finish()
        }
    }

    impl MetalResidentQwen4Session {
        /// Uploads all Qwen4 weights to Apple Silicon unified memory, compiles the embedded
        /// MSL shaders once, and pre-allocates all GPU-resident states and scratch buffers.
        /// Selects KV storage precision from `TV_QWEN4_KV_MODE` (`fp16` default, or `fp8`/`int8`/`int4`).
        pub fn new(upload: Qwen4ModelUpload) -> Result<Self, String> {
            Self::new_with_kv_mode(upload, KvStorageMode::from_env())
        }

        /// Same as [`Self::new`] with an explicit [`KvStorageMode`] (`Fp16`, `Fp8E4m3`, `Int8`, `Int4`).
        pub fn new_with_kv_mode(
            upload: Qwen4ModelUpload,
            requested_kv_mode: KvStorageMode,
        ) -> Result<Self, String> {
            let ple_in_dim = validate_upload(&upload)?;
            let config = upload.config;
            let kv_mode = if requested_kv_mode == KvStorageMode::Int4
                && config.full_attn_head_dim % 32 != 0
            {
                KvStorageMode::Fp8E4m3
            } else {
                requested_kv_mode
            };

            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;

            let quant_lib = compile_library(&device, MSL_QWEN4_QUANT_KERNELS)
                .map_err(|e| format!("compile Qwen4 quant MSL: {e}"))?;
            let q4_lib = compile_library(&device, MSL_QWEN4_Q4_KERNELS)
                .map_err(|e| format!("compile Qwen4 Q4_0 MSL: {e}"))?;
            let arch_lib = compile_library(&device, MSL_QWEN4_ARCH_KERNELS)
                .map_err(|e| format!("compile Qwen4 arch MSL: {e}"))?;
            let tok2_lib = compile_library(&device, MSL_QWEN4_2TOK_KERNELS)
                .map_err(|e| format!("compile Qwen4 2-tok MSL: {e}"))?;
            let p_quant = |name: &str| {
                pipeline_from_library(&device, &quant_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let p_q4 = |name: &str| {
                pipeline_from_library(&device, &q4_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let p_arch = |name: &str| {
                pipeline_from_library(&device, &arch_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let psos = Qwen4Pipelines {
                gemv: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_gemv")?,
                gemv_q4_0: p_q4("tv_q4r_gemv_q4_0")?,
                shexp_gate_up_q8_0: p_quant("tv_q4r_shexp_gate_up_swiglu_q8_0")?,
                shexp_gate_up_q4_0: p_q4("tv_q4r_shexp_gate_up_swiglu_q4_0")?,
                hc_down_silu_q8_0: p_quant("tv_q4r_hc_down_inject_silu_q8_0")?,
                hc_down_silu_q4_0: p_q4("tv_q4r_hc_down_inject_silu_q4_0")?,
                hc_up_mix_q8_0: p_quant("tv_q4r_hc_up_mix_reduce_q8_0")?,
                hc_up_mix_q4_0: p_q4("tv_q4r_hc_up_mix_reduce_q4_0")?,
                gemv_q8_0_hc_combine: p_quant("tv_q4r_gemv_q8_0_hc_combine")?,
                gemv_q4_0_hc_combine: p_q4("tv_q4r_gemv_q4_0_hc_combine")?,
                shexp_down_ffn_combine_q8_0: p_quant("tv_q4r_shexp_down_ffn_combine_q8_0")?,
                shexp_down_ffn_combine_q4_0: p_q4("tv_q4r_shexp_down_ffn_combine_q4_0")?,
                moe_gate_up: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_moe_gate_up_swiglu")?,
                moe_proj: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_moe_proj")?,
                moe_down: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_moe_down_sum")?,
                broadcast_hc: p_arch("tv_q4r_broadcast_hc")?,
                load_batch_token: p_arch("tv_q4r_load_batch_token")?,
                hc_grouped_rmsnorm: p_arch("tv_q4r_hc_grouped_rmsnorm")?,
                hc_scale_silu: p_arch("tv_q4r_hc_scale_silu")?,
                hc_mix_reduce: p_arch("tv_q4r_hc_mix_reduce")?,
                hc_combine_add: p_arch("tv_q4r_hc_combine_add")?,
                ple_gate_and_norm: p_arch("tv_q4r_ple_gate_and_norm")?,
                ple_dilated_conv_add: p_arch("tv_q4r_ple_dilated_conv_add")?,
                deltanet_conv1d_silu: p_arch("tv_q4r_deltanet_conv1d_silu")?,
                deltanet_fused_step: p_arch("tv_q4r_deltanet_fused_step_norm_gate")?,
                gqa_qknorm_rope_kv: p_arch("tv_q4r_gqa_qknorm_rope_kv_store")?,
                gqa_decode_attn: p_arch("tv_q4r_gqa_decode_attn_gated")?,
                gqa_splitkv_stage1: pipeline_from_library(
                    &device,
                    &tok2_lib,
                    "tv_q4m_gqa_splitkv_stage1",
                )
                .map_err(|e| format!("compile PSO splitkv_s1: {e}"))?,
                gqa_splitkv_grouped_stage1: pipeline_from_library(
                    &device,
                    &tok2_lib,
                    "tv_q4m_gqa_splitkv_grouped_stage1",
                )
                .map_err(|e| format!("compile PSO splitkv_grp_s1: {e}"))?,
                gqa_splitkv_reduce: pipeline_from_library(
                    &device,
                    &tok2_lib,
                    "tv_q4m_gqa_splitkv_reduce",
                )
                .map_err(|e| format!("compile PSO splitkv_rd: {e}"))?,
                moe_router_topk: p_arch("tv_q4r_moe_router_softmax_topk")?,
                swiglu_mul: p_arch("tv_q4r_swiglu_mul")?,
                shexp_gated_add: p_arch("tv_q4r_shexp_gated_add")?,
                argmax_stage1: p_arch("tv_q4r_argmax_stage1")?,
                argmax_stage2: p_arch("tv_q4r_argmax_stage2")?,
            };
            let quant_kv_psos = match kv_mode {
                KvStorageMode::Fp16 => None,
                KvStorageMode::Fp8E4m3 | KvStorageMode::Int8 | KvStorageMode::Int4 => {
                    let qkv_lib = compile_library(&device, MSL_QWEN4_KV_QUANT_AND_FUSED_SOURCE)
                        .map_err(|e| format!("compile Qwen4 quant KV MSL: {e}"))?;
                    let (store_name, attn_name) = match kv_mode {
                        KvStorageMode::Fp8E4m3 => (
                            "tv_q4r_gqa_qknorm_rope_kv_store_fp8",
                            "tv_q4r_gqa_decode_attn_fp8_gated",
                        ),
                        KvStorageMode::Int8 => (
                            "tv_q4r_gqa_qknorm_rope_kv_store_int8",
                            "tv_q4r_gqa_decode_attn_int8_gated",
                        ),
                        KvStorageMode::Int4 => (
                            "tv_q4r_gqa_qknorm_rope_kv_store_int4",
                            "tv_q4r_gqa_decode_attn_int4_gated",
                        ),
                        KvStorageMode::Fp16 => unreachable!(),
                    };
                    Some(ResidentQuantKvPsos {
                        store_kv: pipeline_from_library(&device, &qkv_lib, store_name)
                            .map_err(|e| format!("compile PSO {store_name}: {e}"))?,
                        decode_attn: pipeline_from_library(&device, &qkv_lib, attn_name)
                            .map_err(|e| format!("compile PSO {attn_name}: {e}"))?,
                    })
                }
            };

            let mut layers = Vec::with_capacity(config.num_layers);
            for layer in upload.layers {
                let hc_attn = upload_hc(&device, layer.hc_attn)?;
                let ple = match layer.ple {
                    Some(p) => Some(upload_ple(&device, p, &config)?),
                    None => None,
                };
                let attn = match layer.attn {
                    Qwen4AttnUpload::DeltaNet(dn) => {
                        let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
                        let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
                        let conv_ch = 2 * k_total + v_total;
                        let hist_steps = config.deltanet_conv_kernel.saturating_sub(1);
                        let conv_hist_bytes = hist_steps * conv_ch * core::mem::size_of::<f32>();
                        let state_bytes = config.deltanet_num_v_heads
                            * config.deltanet_k_dim
                            * config.deltanet_v_dim
                            * core::mem::size_of::<f32>();
                        GpuAttnLayer::DeltaNet(GpuDeltaNetLayer {
                            qkv_gate: upload_matrix(&device, dn.qkv_gate)?,
                            beta_alpha: upload_matrix(&device, dn.beta_alpha)?,
                            conv1d: upload_f32_vec(&device, dn.conv1d)?,
                            ssm_a: upload_f32_vec(&device, dn.ssm_a)?,
                            dt_bias: upload_f32_vec(&device, dn.dt_bias)?,
                            ssm_norm: upload_f32_vec(&device, dn.ssm_norm)?,
                            ssm_out: upload_matrix(&device, dn.ssm_out)?,
                            conv_hist: alloc_zeroed_buf(&device, conv_hist_bytes)?,
                            conv_hist_bytes,
                            state: alloc_zeroed_buf(&device, state_bytes)?,
                            state_bytes,
                        })
                    }
                    Qwen4AttnUpload::FullAttn(fa) => {
                        let q_total = config.full_attn_heads * config.full_attn_head_dim;
                        let fused_q_gate = fa.wq.rows == 2 * q_total;
                        let kv_rows = config.full_attn_kv_heads * config.max_seq_len;
                        let (kv_cache_bytes, kv_scales_bytes) = match kv_mode {
                            KvStorageMode::Fp16 => (
                                kv_rows * config.full_attn_head_dim * core::mem::size_of::<u16>(),
                                0,
                            ),
                            KvStorageMode::Fp8E4m3 | KvStorageMode::Int8 => (
                                kv_rows * config.full_attn_head_dim,
                                kv_rows * core::mem::size_of::<u16>(),
                            ),
                            KvStorageMode::Int4 => {
                                let groups = config.full_attn_head_dim / 32;
                                (
                                    kv_rows * groups * 16,
                                    kv_rows * groups * core::mem::size_of::<u16>(),
                                )
                            }
                        };
                        let (k_scales, v_scales) = if kv_scales_bytes > 0 {
                            (
                                Some(alloc_zeroed_buf(&device, kv_scales_bytes)?),
                                Some(alloc_zeroed_buf(&device, kv_scales_bytes)?),
                            )
                        } else {
                            (None, None)
                        };
                        GpuAttnLayer::FullAttn(GpuFullAttnLayer {
                            wq: upload_matrix(&device, fa.wq)?,
                            wk: upload_matrix(&device, fa.wk)?,
                            wv: upload_matrix(&device, fa.wv)?,
                            wo: upload_matrix(&device, fa.wo)?,
                            q_norm: upload_f32_vec(&device, fa.q_norm)?,
                            k_norm: upload_f32_vec(&device, fa.k_norm)?,
                            k_cache: alloc_zeroed_buf(&device, kv_cache_bytes)?,
                            v_cache: alloc_zeroed_buf(&device, kv_cache_bytes)?,
                            k_scales,
                            v_scales,
                            kv_cache_bytes,
                            kv_scales_bytes,
                            fused_q_gate,
                        })
                    }
                };
                let hc_ffn = upload_hc(&device, layer.hc_ffn)?;
                let moe = GpuMoeLayer {
                    router_w: upload_f32_vec(&device, layer.moe.router_w)?,
                    shexp_gate_inp: upload_f32_vec(&device, layer.moe.shexp_gate_inp)?,
                    gate_exps: upload_expert_slab(&device, layer.moe.gate_exps)?,
                    up_exps: upload_expert_slab(&device, layer.moe.up_exps)?,
                    down_exps: upload_expert_slab(&device, layer.moe.down_exps)?,
                    shexp_gate: upload_matrix(&device, layer.moe.shexp_gate)?,
                    shexp_up: upload_matrix(&device, layer.moe.shexp_up)?,
                    shexp_down: upload_matrix(&device, layer.moe.shexp_down)?,
                };
                layers.push(GpuLayer {
                    hc_attn,
                    ple,
                    attn,
                    hc_ffn,
                    moe,
                });
            }

            let output_hc = upload_hc(&device, upload.output_hc)?;
            let output_weight = upload_matrix(&device, upload.output_weight)?;

            let f32_sz = core::mem::size_of::<f32>();
            let hc_dim = config.hc_count * config.hidden_size;
            let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
            let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;
            let q_total = config.full_attn_heads * config.full_attn_head_dim;
            let kv_total = config.full_attn_kv_heads * config.full_attn_head_dim;

            let scratch = Qwen4ScratchBuffers {
                token_embd: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                ple_emb: alloc_zeroed_buf(&device, ple_in_dim.max(1) * f32_sz)?,
                res_hc: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                hc_xn: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                hc_lo_inject: alloc_zeroed_buf(
                    &device,
                    (config.hc_low_rank + config.hc_count) * f32_sz,
                )?,
                hc_lo_silu: alloc_zeroed_buf(&device, config.hc_low_rank * f32_sz)?,
                hc_inject: alloc_zeroed_buf(&device, config.hc_count * f32_sz)?,
                hc_gate: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                cur: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                block_out: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                ple_key_out: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                ple_val_out: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                ple_gated: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                ple_normed: alloc_zeroed_buf(&device, hc_dim * f32_sz)?,
                dn_qkv_z: alloc_zeroed_buf(&device, (conv_ch + v_total).max(1) * f32_sz)?,
                dn_qkv_conv: alloc_zeroed_buf(&device, conv_ch.max(1) * f32_sz)?,
                dn_ba: alloc_zeroed_buf(
                    &device,
                    (2 * config.deltanet_num_v_heads).max(1) * f32_sz,
                )?,
                dn_out: alloc_zeroed_buf(&device, v_total.max(1) * f32_sz)?,
                gqa_q_full: alloc_zeroed_buf(&device, (2 * q_total).max(1) * f32_sz)?,
                gqa_k_cur: alloc_zeroed_buf(&device, kv_total.max(1) * f32_sz)?,
                gqa_v_cur: alloc_zeroed_buf(&device, kv_total.max(1) * f32_sz)?,
                gqa_q_rot: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_q_gate: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_ctx: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_split_m: alloc_zeroed_buf(
                    &device,
                    config.full_attn_heads.max(1) * 16 * f32_sz,
                )?,
                gqa_split_l: alloc_zeroed_buf(
                    &device,
                    config.full_attn_heads.max(1) * 16 * f32_sz,
                )?,
                gqa_split_o: alloc_zeroed_buf(&device, q_total.max(1) * 16 * f32_sz)?,
                moe_router_logits: alloc_zeroed_buf(&device, config.num_experts.max(1) * f32_sz)?,
                moe_top_ids: alloc_zeroed_buf(
                    &device,
                    config.expert_top_k * core::mem::size_of::<u32>(),
                )?,
                moe_top_weights: alloc_zeroed_buf(&device, (config.expert_top_k + 1) * f32_sz)?,
                moe_hidden: alloc_zeroed_buf(
                    &device,
                    config.expert_top_k * config.expert_ffn_dim * f32_sz,
                )?,
                moe_up_tmp: alloc_zeroed_buf(
                    &device,
                    config.expert_top_k * config.expert_ffn_dim * f32_sz,
                )?,
                shexp_gate_out: alloc_zeroed_buf(&device, config.shared_ffn_dim * f32_sz)?,
                shexp_up_out: alloc_zeroed_buf(&device, config.shared_ffn_dim * f32_sz)?,
                shexp_hidden: alloc_zeroed_buf(&device, config.shared_ffn_dim * f32_sz)?,
                shexp_out: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                logits: alloc_zeroed_buf(&device, config.vocab_size * f32_sz)?,
                argmax_s1_vals: alloc_zeroed_buf(&device, 256 * f32_sz)?,
                argmax_s1_idxs: alloc_zeroed_buf(&device, 256 * core::mem::size_of::<u32>())?,
                argmax_out: alloc_zeroed_buf(&device, core::mem::size_of::<u32>())?,
            };

            Ok(Self {
                device,
                queue,
                config,
                ple_in_dim,
                psos,
                kv_mode,
                quant_kv_psos,
                layers,
                output_hc,
                output_weight,
                scratch,
                batch_token_staging: None,
                batch_ple_staging: None,
                conv_step: 0,
                mtp: None,
                prefill16: None,
                qwen35_dense: None,
            })
        }

        /// Returns the active GPU KV cache storage mode (`Fp16`, `Fp8E4m3`, `Int8`, or `Int4`).
        #[must_use]
        pub const fn kv_storage_mode(&self) -> KvStorageMode {
            self.kv_mode
        }

        /// Returns the total allocated GPU KV cache footprint in bytes across all FullAttn layers
        /// (K + V payloads plus scale buffers when quantized).
        #[must_use]
        pub fn total_kv_cache_bytes(&self) -> usize {
            if let Some(d) = &self.qwen35_dense {
                return d.total_kv_cache_bytes();
            }
            self.layers
                .iter()
                .map(|layer| match &layer.attn {
                    GpuAttnLayer::FullAttn(fa) => 2 * (fa.kv_cache_bytes + fa.kv_scales_bytes),
                    GpuAttnLayer::DeltaNet(_) => 0,
                })
                .sum()
        }

        /// Resets all GPU-resident recurrent states (DeltaNet state + conv1d history,
        /// PLE dilated conv1d history, FullAttn KV caches, and MTP KV cache) and resets sequence step to 0.
        pub fn reset_state(&mut self) {
            if let Some(d) = &mut self.qwen35_dense {
                d.reset_state();
                return;
            }
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    zero_shared_buffer(&ple.conv_hist, ple.conv_hist_bytes);
                }
                match &layer.attn {
                    GpuAttnLayer::DeltaNet(dn) => {
                        zero_shared_buffer(&dn.conv_hist, dn.conv_hist_bytes);
                        zero_shared_buffer(&dn.state, dn.state_bytes);
                    }
                    GpuAttnLayer::FullAttn(fa) => {
                        zero_shared_buffer(&fa.k_cache, fa.kv_cache_bytes);
                        zero_shared_buffer(&fa.v_cache, fa.kv_cache_bytes);
                        if let Some(ks) = &fa.k_scales {
                            zero_shared_buffer(ks, fa.kv_scales_bytes);
                        }
                        if let Some(vs) = &fa.v_scales {
                            zero_shared_buffer(vs, fa.kv_scales_bytes);
                        }
                    }
                }
            }
            if let Some(mtp) = &self.mtp {
                mtp.reset_kv_cache();
            }
            self.conv_step = 0;
        }

        /// Executes one full forward pass + GPU argmax inside a single `MTLCommandBuffer`
        /// and returns the winning token ID.
        pub fn step_token_argmax(
            &mut self,
            token_embd: &[f32],
            ple_emb: Option<&[f32]>,
            pos: usize,
        ) -> Result<u32, String> {
            if let Some(d) = &mut self.qwen35_dense {
                return d.step_token_argmax(token_embd, pos);
            }
            self.run_step(token_embd, ple_emb, pos, false, true)?;
            read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read argmax scalar: {e}"))
        }

        /// Executes one full forward pass inside a single `MTLCommandBuffer` and returns
        /// the full `vocab_size` logits vector.
        pub fn step_token_logits(
            &mut self,
            token_embd: &[f32],
            ple_emb: Option<&[f32]>,
            pos: usize,
        ) -> Result<Vec<f32>, String> {
            if let Some(d) = &mut self.qwen35_dense {
                return d.step_token_logits(token_embd, pos);
            }
            self.run_step(token_embd, ple_emb, pos, false, false)?;
            read_shared_output_buffer(&self.scratch.logits, self.config.vocab_size)
                .map_err(|e| format!("read logits buffer: {e}"))
        }

        /// Executes all decoder layers inside a single `MTLCommandBuffer` while skipping
        /// `output_hc`, the LM head projection, and argmax (for non-final prompt prefill tokens).
        pub fn step_token_prefill_only(
            &mut self,
            token_embd: &[f32],
            ple_emb: Option<&[f32]>,
            pos: usize,
        ) -> Result<(), String> {
            if let Some(d) = &mut self.qwen35_dense {
                return d.step_token_prefill_only(token_embd, pos);
            }
            self.run_step(token_embd, ple_emb, pos, true, false)
        }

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

        fn encode_ple(&self, encoder: &AnyObject, ple: &GpuPleLayer, conv_step: usize) {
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

        fn encode_deltanet(&self, encoder: &AnyObject, dn: &GpuDeltaNetLayer, conv_step: usize) {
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

        fn encode_decoder_layers(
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

    include!("metal_qwen4_resident_batch.rs");
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) mod imp {
    use super::{Qwen4ModelUpload, validate_upload};
    use crate::metal_qwen4_kv_sparse_wire::KvStorageMode;

    /// Stub for non-macOS or non-`metal`-feature builds.
    #[derive(Debug)]
    pub struct MetalResidentQwen4Session;

    impl MetalResidentQwen4Session {
        pub fn new(upload: Qwen4ModelUpload) -> Result<Self, String> {
            Self::new_with_kv_mode(upload, KvStorageMode::from_env())
        }

        pub fn new_with_kv_mode(
            upload: Qwen4ModelUpload,
            _kv_mode: KvStorageMode,
        ) -> Result<Self, String> {
            let _ = validate_upload(&upload)?;
            Err("Metal resident Qwen4 requires macOS with metal feature".to_string())
        }

        #[must_use]
        pub const fn kv_storage_mode(&self) -> KvStorageMode {
            KvStorageMode::Fp16
        }

        #[must_use]
        pub fn total_kv_cache_bytes(&self) -> usize {
            0
        }

        pub fn reset_state(&mut self) {}

        pub fn step_token_argmax(
            &mut self,
            _token_embd: &[f32],
            _ple_emb: Option<&[f32]>,
            _pos: usize,
        ) -> Result<u32, String> {
            Err("Metal resident Qwen4 requires macOS with metal feature".to_string())
        }

        pub fn step_token_logits(
            &mut self,
            _token_embd: &[f32],
            _ple_emb: Option<&[f32]>,
            _pos: usize,
        ) -> Result<Vec<f32>, String> {
            Err("Metal resident Qwen4 requires macOS with metal feature".to_string())
        }

        pub fn step_token_prefill_only(
            &mut self,
            _token_embd: &[f32],
            _ple_emb: Option<&[f32]>,
            _pos: usize,
        ) -> Result<(), String> {
            Err("Metal resident Qwen4 requires macOS with metal feature".to_string())
        }

        pub fn prefill_tokens_batch(
            &mut self,
            _token_embds: &[&[f32]],
            _ple_embs: &[Option<&[f32]>],
            _start_pos: usize,
        ) -> Result<(), String> {
            Err("Metal resident Qwen4 requires macOS with metal feature".to_string())
        }
    }
}

pub use imp::MetalResidentQwen4Session;
pub use metal_qwen35_dense::imp::Qwen35SlotFactory;
