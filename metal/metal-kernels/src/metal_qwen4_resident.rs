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
    use crate::metal_qwen4_q4_msl::MSL_QWEN4_Q4_KERNELS;
    use crate::metal_qwen4_resident_msl::{MSL_QWEN4_ARCH_KERNELS, MSL_QWEN4_QUANT_KERNELS};

    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aBatchLoadParams, Q4aHcParams, Q4aVecParams, Q4rShexpDownHcParams,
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
