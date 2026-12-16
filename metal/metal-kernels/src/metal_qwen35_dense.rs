//! Single-stream dense-FFN Qwen3.5 (`general.architecture == "qwen35"`) Metal GPU resident
//! runtime attached to `MetalResidentQwen4Session`.
//!
//! Architecture:
//! - Immutable read-only weights, config, and compiled Metal 4 NAX / K-Quant / DeltaNet / GQA
//!   pipelines live in `Arc<Qwen35SharedWeights>` so `clone_shared_qwen35_slot()` creates true
//!   concurrent duplex inference slots sharing weights zero-copy with dedicated command queues.
//! - Batched prefill (`Q35_PREFILL_CHUNK = 64`) executes Metal 4 NAX / `simdgroup_half8x8`
//!   `BK=64` GEMMs (`KqFastPipelines`), fused SwiGLU FFN GEMM, in-register multi-token Conv1d,
//!   register-resident 128x128 multi-token Gated DeltaNet (64x state DRAM reduction), and
//!   batched causal FP16 GQA inside a single serial `MTLComputeCommandEncoder` per chunk.
//! - Single-token decode (`M = 1`) uses a zero-barrier serial `MTLComputeCommandEncoder`,
//!   vectorized 8/16-lane K-Quant GEMVs + fused Q4_K SwiGLU, and fused residual-add + next-norm.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;
    use std::sync::Arc;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };

    use crate::metal_batch_decode_msl::MAX_BATCH_DECODE_TOKENS;
    use crate::metal_gemma4_kquant_msl::MSL_KQUANT_FAST_KERNELS;
    use crate::metal_gemma4_state::{KqFastPipelines, build_kq_psos};
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        compile_with_optional_metal4_nax, pipeline_from_library, read_shared_output_buffer,
        read_shared_u32_scalar,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_kv_sparse_wire::KvStorageMode;
    use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
    use crate::metal_qwen4_q4_msl::MSL_QWEN4_Q4_KERNELS;
    use crate::metal_qwen4_resident::imp::{
        GpuHcWeights, GpuQuantMatrix, MetalResidentQwen4Session, MtlBuf, MtlPso, QuantPsoTable,
        Qwen4Pipelines, Qwen4ScratchBuffers, alloc_zeroed_buf, encode_dispatch, mtl_sz,
        upload_f32_vec, upload_matrix, write_shared_f32, write_shared_f32_at, zero_shared_buffer,
    };
    use crate::metal_qwen4_resident_msl::{MSL_QWEN4_ARCH_KERNELS, MSL_QWEN4_QUANT_KERNELS};
    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aGqaParams, Q4aVecParams, Q4rGemvParams,
    };
    use crate::metal_qwen4_resident_types::{
        Qwen4QuantKind, Qwen4ResidentConfig, Qwen35AttnUpload, Qwen35DenseConfig,
        Qwen35DenseModelUpload, validate_qwen35_dense_upload,
    };
    use crate::metal_qwen35_msl::MSL_QWEN35_DENSE_KERNELS;
    use crate::metal_resident_1m::{initial_kv_capacity_for_1m, next_growing_kv_capacity};

    /// Maximum tokens per batched Metal 4 NAX prefill command buffer chunk.
    pub(super) const Q35_PREFILL_CHUNK: usize = 64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Q35NormParams {
        pub(super) hidden_size: u32,
        pub(super) m_tokens: u32,
        pub(super) eps: f32,
        pub(super) _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Q35VecParams {
        pub(super) count: u32,
        pub(super) _pad0: u32,
        pub(super) _pad1: u32,
        pub(super) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Q35ConvMParams {
        pub(super) channels: u32,
        pub(super) in_stride: u32,
        pub(super) kernel_size: u32,
        pub(super) hist_steps: u32,
        pub(super) step_idx: u32,
        pub(super) m_tokens: u32,
        pub(super) _pad0: u32,
        pub(super) _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Q35DeltaNetMParams {
        pub(super) num_k_heads: u32,
        pub(super) num_v_heads: u32,
        pub(super) k_dim: u32,
        pub(super) v_dim: u32,
        pub(super) z_stride: u32,
        pub(super) z_offset: u32,
        pub(super) flags: u32,
        pub(super) m_tokens: u32,
        pub(super) eps: f32,
        pub(super) _pad0: u32,
        pub(super) _pad1: u32,
        pub(super) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct Q35GqaMParams {
        pub(super) num_q_heads: u32,
        pub(super) num_kv_heads: u32,
        pub(super) head_dim: u32,
        pub(super) rotary_dim: u32,
        pub(super) pos0: u32,
        pub(super) max_seq_len: u32,
        pub(super) fused_q_gate: u32,
        pub(super) rope_neox: u32,
        pub(super) m_tokens: u32,
        pub(super) eps: f32,
        pub(super) rope_theta: f32,
        pub(super) _pad: u32,
    }

    pub(super) fn encode_dispatch_off(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes_arg: Option<(*const c_void, usize, usize)>,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Valid active MTLComputeCommandEncoder, PSO, and buffer slices.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            for (idx, &(buf, off)) in bufs.iter().enumerate() {
                let _: () = msg_send![encoder, setBuffer: buf, offset: off, atIndex: idx];
            }
            if let Some((ptr, len, idx)) = bytes_arg {
                let _: () = msg_send![encoder, setBytes: ptr, length: len, atIndex: idx];
            }
            let _: () = msg_send![encoder, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    pub(super) struct Qwen35Pipelines {
        pub(super) gemv: QuantPsoTable,
        pub(super) gemv_q4_0: MtlPso,
        pub(super) kq: KqFastPipelines,
        pub(super) rmsnorm_m: MtlPso,
        pub(super) res_add_next_norm_m: MtlPso,
        pub(super) residual_add_m: MtlPso,
        pub(super) swiglu_mul_m: MtlPso,
        pub(super) conv1d_silu_m: MtlPso,
        pub(super) deltanet_fused_m: MtlPso,
        pub(super) gqa_qknorm_rope_kv_m: MtlPso,
        pub(super) gqa_prefill_attn_m: MtlPso,
        pub(super) gqa_decode_attn: MtlPso,
        pub(super) gqa_splitkv_stage1: MtlPso,
        pub(super) gqa_splitkv_grouped_stage1: MtlPso,
        pub(super) gqa_splitkv_reduce: MtlPso,
        pub(super) argmax_stage1: MtlPso,
        pub(super) argmax_stage2: MtlPso,
    }

    pub(super) struct GpuQwen35DeltaNetWeights {
        pub(super) qkv: GpuQuantMatrix,
        pub(super) gate: Option<GpuQuantMatrix>,
        pub(super) beta_alpha: GpuQuantMatrix,
        pub(super) conv1d: MtlBuf,
        pub(super) ssm_a: MtlBuf,
        pub(super) dt_bias: MtlBuf,
        pub(super) ssm_norm: MtlBuf,
        pub(super) ssm_out: GpuQuantMatrix,
        pub(super) conv_hist_bytes: usize,
        pub(super) state_bytes: usize,
    }

    pub(super) struct GpuQwen35FullAttnWeights {
        pub(super) wq: GpuQuantMatrix,
        pub(super) wk: GpuQuantMatrix,
        pub(super) wv: GpuQuantMatrix,
        pub(super) wo: GpuQuantMatrix,
        pub(super) q_norm: MtlBuf,
        pub(super) k_norm: MtlBuf,
        pub(super) fused_q_gate: bool,
    }

    pub(super) enum GpuQwen35AttnWeights {
        DeltaNet(GpuQwen35DeltaNetWeights),
        FullAttn(GpuQwen35FullAttnWeights),
    }

    pub(super) struct GpuQwen35DenseFfn {
        pub(super) gate: GpuQuantMatrix,
        pub(super) up: GpuQuantMatrix,
        pub(super) down: GpuQuantMatrix,
    }

    pub(super) struct GpuQwen35LayerWeights {
        pub(super) attn_norm: MtlBuf,
        pub(super) attn: GpuQwen35AttnWeights,
        pub(super) ffn_norm: MtlBuf,
        pub(super) ffn: GpuQwen35DenseFfn,
    }

    /// Immutable read-only Qwen3.5 weights, config, and compiled Metal pipelines shared zero-copy
    /// across all concurrent duplex inference slots.
    pub(super) struct Qwen35SharedWeights {
        pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(super) config: Qwen35DenseConfig,
        pub(super) psos: Qwen35Pipelines,
        pub(super) layers: Vec<GpuQwen35LayerWeights>,
        pub(super) output_norm: MtlBuf,
        pub(super) output_weight: GpuQuantMatrix,
    }

    // SAFETY: `Qwen35SharedWeights` holds only immutable Metal weights, PSOs, and MTLDevice
    // which are thread-safe for concurrent read-only command encoding on distinct queues.
    unsafe impl Send for Qwen35SharedWeights {}
    unsafe impl Sync for Qwen35SharedWeights {}

    pub(crate) struct Qwen35DeltaNetState {
        pub(crate) conv_hist: MtlBuf,
        pub(crate) conv_hist_bytes: usize,
        pub(crate) state: MtlBuf,
        pub(crate) state_bytes: usize,
    }

    pub(crate) struct Qwen35FullAttnState {
        pub(crate) k_cache: MtlBuf,
        pub(crate) v_cache: MtlBuf,
        pub(crate) kv_cache_bytes: usize,
    }

    pub(crate) enum Qwen35LayerState {
        DeltaNet(Qwen35DeltaNetState),
        FullAttn(Qwen35FullAttnState),
    }

    pub(super) struct Qwen35Scratch {
        pub(super) hidden: MtlBuf,
        pub(super) cur: MtlBuf,
        pub(super) block_out: MtlBuf,
        pub(super) dn_qkv: MtlBuf,
        pub(super) dn_z: MtlBuf,
        pub(super) dn_qkv_conv: MtlBuf,
        pub(super) dn_ba: MtlBuf,
        pub(super) dn_out: MtlBuf,
        pub(super) gqa_q_full: MtlBuf,
        pub(super) gqa_k_cur: MtlBuf,
        pub(super) gqa_v_cur: MtlBuf,
        pub(super) gqa_q_rot: MtlBuf,
        pub(super) gqa_q_gate: MtlBuf,
        pub(super) gqa_ctx: MtlBuf,
        pub(super) gqa_split_m: MtlBuf,
        pub(super) gqa_split_l: MtlBuf,
        pub(super) gqa_split_o: MtlBuf,
        pub(super) ffn_gate_out: MtlBuf,
        pub(super) ffn_up_out: MtlBuf,
        pub(super) ffn_hidden: MtlBuf,
        pub(super) logits: MtlBuf,
        pub(super) batch_logits: MtlBuf,
        pub(super) batch_logits_slots: usize,
        pub(super) argmax_s1_vals: MtlBuf,
        pub(super) argmax_s1_idxs: MtlBuf,
        pub(super) argmax_out: MtlBuf,
    }

    fn alloc_q35_slot_state(
        shared: &Qwen35SharedWeights,
    ) -> Result<(Vec<Qwen35LayerState>, Qwen35Scratch, usize), String> {
        let dev = &shared.device;
        let c = &shared.config;
        let kv_cap = initial_kv_capacity_for_1m(c.max_seq_len);
        let mut layer_states = Vec::with_capacity(shared.layers.len());
        for ly in &shared.layers {
            let st = match &ly.attn {
                GpuQwen35AttnWeights::DeltaNet(dn) => {
                    Qwen35LayerState::DeltaNet(Qwen35DeltaNetState {
                        conv_hist: alloc_zeroed_buf(dev, dn.conv_hist_bytes)?,
                        conv_hist_bytes: dn.conv_hist_bytes,
                        state: alloc_zeroed_buf(dev, dn.state_bytes)?,
                        state_bytes: dn.state_bytes,
                    })
                }
                GpuQwen35AttnWeights::FullAttn(_) => {
                    let kv_cache_bytes = c.full_attn_kv_heads
                        * kv_cap
                        * c.full_attn_head_dim
                        * core::mem::size_of::<u16>();
                    let k_cache = alloc_shared_buffer(dev, kv_cache_bytes.max(16))
                        .map_err(|e| format!("alloc Qwen35 k_cache: {e}"))?;
                    let v_cache = alloc_shared_buffer(dev, kv_cache_bytes.max(16))
                        .map_err(|e| format!("alloc Qwen35 v_cache: {e}"))?;
                    Qwen35LayerState::FullAttn(Qwen35FullAttnState {
                        k_cache,
                        v_cache,
                        kv_cache_bytes,
                    })
                }
            };
            layer_states.push(st);
        }

        let f32_sz = core::mem::size_of::<f32>();
        let b_m = Q35_PREFILL_CHUNK;
        let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
        let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let q_total = c.full_attn_heads * c.full_attn_head_dim;
        let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
        let unz = |elems: usize| -> Result<MtlBuf, String> {
            alloc_shared_buffer(dev, elems.max(1) * f32_sz)
                .map_err(|e| format!("alloc Qwen35 scratch ({elems} f32): {e}"))
        };

        let scratch = Qwen35Scratch {
            hidden: unz(b_m * c.hidden_size)?,
            cur: unz(b_m * c.hidden_size)?,
            block_out: unz(b_m * c.hidden_size)?,
            dn_qkv: unz(b_m * (conv_ch + v_total).max(1))?,
            dn_z: unz(b_m * v_total.max(1))?,
            dn_qkv_conv: unz(b_m * conv_ch.max(1))?,
            dn_ba: unz(b_m * (2 * c.deltanet_num_v_heads).max(1))?,
            dn_out: unz(b_m * v_total.max(1))?,
            gqa_q_full: unz(b_m * (2 * q_total).max(1))?,
            gqa_k_cur: unz(b_m * kv_total.max(1))?,
            gqa_v_cur: unz(b_m * kv_total.max(1))?,
            gqa_q_rot: unz(b_m * q_total.max(1))?,
            gqa_q_gate: unz(b_m * q_total.max(1))?,
            gqa_ctx: unz(b_m * q_total.max(1))?,
            gqa_split_m: unz(c.full_attn_heads.max(1) * 16)?,
            gqa_split_l: unz(c.full_attn_heads.max(1) * 16)?,
            gqa_split_o: unz(q_total.max(1) * 16)?,
            ffn_gate_out: unz(b_m * c.ffn_dim)?,
            ffn_up_out: unz(b_m * c.ffn_dim)?,
            ffn_hidden: unz(b_m * c.ffn_dim)?,
            logits: unz(c.vocab_size)?,
            batch_logits: unz(4)?,
            batch_logits_slots: 0,
            argmax_s1_vals: unz(256)?,
            argmax_s1_idxs: alloc_zeroed_buf(dev, 256 * core::mem::size_of::<u32>())?,
            argmax_out: alloc_zeroed_buf(
                dev,
                MAX_BATCH_DECODE_TOKENS * core::mem::size_of::<u32>(),
            )?,
        };
        Ok((layer_states, scratch, kv_cap))
    }

    pub(crate) struct Qwen35DenseRuntime {
        pub(super) shared: Arc<Qwen35SharedWeights>,
        pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(crate) layer_states: Vec<Qwen35LayerState>,
        pub(super) scratch: Qwen35Scratch,
        pub(crate) conv_step: usize,
        pub(crate) kv_cap: usize,
        pub(crate) kv_high_water_pos: usize,
    }

    impl Qwen35DenseRuntime {
        pub(crate) fn new(
            device: Retained<ProtocolObject<dyn MTLDevice>>,
            queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
            upload: Qwen35DenseModelUpload,
        ) -> Result<Self, String> {
            validate_qwen35_dense_upload(&upload)?;
            let config = upload.config;

            let quant_lib = compile_library(&device, MSL_QWEN4_QUANT_KERNELS)
                .map_err(|e| format!("compile Qwen35 quant MSL: {e}"))?;
            let q4_lib = compile_library(&device, MSL_QWEN4_Q4_KERNELS)
                .map_err(|e| format!("compile Qwen35 Q4_0 MSL: {e}"))?;
            let arch_lib = compile_library(&device, MSL_QWEN4_ARCH_KERNELS)
                .map_err(|e| format!("compile Qwen35 arch MSL: {e}"))?;
            let tok2_lib = compile_library(&device, MSL_QWEN4_2TOK_KERNELS)
                .map_err(|e| format!("compile Qwen35 2-tok MSL: {e}"))?;
            let q35_lib = compile_library(&device, MSL_QWEN35_DENSE_KERNELS)
                .map_err(|e| format!("compile Qwen35 dense MSL: {e}"))?;
            let kq_lib = compile_with_optional_metal4_nax(&device, MSL_KQUANT_FAST_KERNELS)
                .map_err(|e| format!("compile Qwen35 K-Quant Metal4 MSL: {e}"))?;

            let p_lib = |lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>, name: &str| {
                pipeline_from_library(&device, lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };

            let psos = Qwen35Pipelines {
                gemv: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_gemv")?,
                gemv_q4_0: p_lib(&q4_lib, "tv_q4r_gemv_q4_0")?,
                kq: build_kq_psos(&device, &kq_lib)?,
                rmsnorm_m: p_lib(&q35_lib, "tv_q35_rmsnorm_m_f32")?,
                res_add_next_norm_m: p_lib(&q35_lib, "tv_q35_res_add_next_norm_m_f32")?,
                residual_add_m: p_lib(&q35_lib, "tv_q35_residual_add_m_f32")?,
                swiglu_mul_m: p_lib(&q35_lib, "tv_q35_swiglu_mul_m_f32")?,
                conv1d_silu_m: p_lib(&q35_lib, "tv_q35_conv1d_silu_m_tok")?,
                deltanet_fused_m: p_lib(&q35_lib, "tv_q35_deltanet_fused_m_tok")?,
                gqa_qknorm_rope_kv_m: p_lib(&q35_lib, "tv_q35_gqa_qknorm_rope_kv_m_tok")?,
                gqa_prefill_attn_m: p_lib(&q35_lib, "tv_q35_gqa_prefill_attn_m_tok")?,
                gqa_decode_attn: p_lib(&arch_lib, "tv_q4r_gqa_decode_attn_gated")?,
                gqa_splitkv_stage1: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_stage1")?,
                gqa_splitkv_grouped_stage1: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_grouped_stage1")?,
                gqa_splitkv_reduce: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_reduce")?,
                argmax_stage1: p_lib(&arch_lib, "tv_q4r_argmax_stage1")?,
                argmax_stage2: p_lib(&arch_lib, "tv_q4r_argmax_stage2")?,
            };

            let mut layers = Vec::with_capacity(config.num_layers);
            for layer in upload.layers {
                let attn_norm = upload_f32_vec(&device, layer.attn_norm)?;
                let attn = match layer.attn {
                    Qwen35AttnUpload::DeltaNet(dn) => {
                        let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
                        let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
                        let conv_ch = 2 * k_total + v_total;
                        let hist_steps = config.deltanet_conv_kernel.saturating_sub(1);
                        let conv_hist_bytes = hist_steps * conv_ch * core::mem::size_of::<f32>();
                        let state_bytes = config.deltanet_num_v_heads
                            * config.deltanet_k_dim
                            * config.deltanet_v_dim
                            * core::mem::size_of::<f32>();
                        let gate = match dn.gate {
                            Some(g) => Some(upload_matrix(&device, g)?),
                            None => None,
                        };
                        GpuQwen35AttnWeights::DeltaNet(GpuQwen35DeltaNetWeights {
                            qkv: upload_matrix(&device, dn.qkv)?,
                            gate,
                            beta_alpha: upload_matrix(&device, dn.beta_alpha)?,
                            conv1d: upload_f32_vec(&device, dn.conv1d)?,
                            ssm_a: upload_f32_vec(&device, dn.ssm_a)?,
                            dt_bias: upload_f32_vec(&device, dn.dt_bias)?,
                            ssm_norm: upload_f32_vec(&device, dn.ssm_norm)?,
                            ssm_out: upload_matrix(&device, dn.ssm_out)?,
                            conv_hist_bytes,
                            state_bytes,
                        })
                    }
                    Qwen35AttnUpload::FullAttn(fa) => {
                        let q_total = config.full_attn_heads * config.full_attn_head_dim;
                        let fused_q_gate = fa.wq.rows == 2 * q_total;
                        GpuQwen35AttnWeights::FullAttn(GpuQwen35FullAttnWeights {
                            wq: upload_matrix(&device, fa.wq)?,
                            wk: upload_matrix(&device, fa.wk)?,
                            wv: upload_matrix(&device, fa.wv)?,
                            wo: upload_matrix(&device, fa.wo)?,
                            q_norm: upload_f32_vec(&device, fa.q_norm)?,
                            k_norm: upload_f32_vec(&device, fa.k_norm)?,
                            fused_q_gate,
                        })
                    }
                };
                let ffn_norm = upload_f32_vec(&device, layer.ffn_norm)?;
                let ffn = GpuQwen35DenseFfn {
                    gate: upload_matrix(&device, layer.ffn.gate)?,
                    up: upload_matrix(&device, layer.ffn.up)?,
                    down: upload_matrix(&device, layer.ffn.down)?,
                };
                layers.push(GpuQwen35LayerWeights {
                    attn_norm,
                    attn,
                    ffn_norm,
                    ffn,
                });
            }

            let output_norm = upload_f32_vec(&device, upload.output_norm)?;
            let output_weight = upload_matrix(&device, upload.output_weight)?;
            let shared = Arc::new(Qwen35SharedWeights {
                device,
                config,
                psos,
                layers,
                output_norm,
                output_weight,
            });
            let (layer_states, scratch, kv_cap) = alloc_q35_slot_state(&shared)?;
            Ok(Self {
                shared,
                queue,
                layer_states,
                scratch,
                conv_step: 0,
                kv_cap,
                kv_high_water_pos: 0,
            })
        }

        pub(crate) fn ensure_kv_capacity(&mut self, needed: usize) -> Result<(), String> {
            if needed <= self.kv_cap {
                return Ok(());
            }
            let c = &self.shared.config;
            let new_cap = next_growing_kv_capacity(self.kv_cap, needed, c.max_seq_len)
                .map_err(|e| format!("grow Qwen35 KV cache: {e}"))?;
            let old_cap = self.kv_cap;
            let n_kvh = c.full_attn_kv_heads;
            let hd = c.full_attn_head_dim;
            let new_bytes = n_kvh
                .checked_mul(new_cap)
                .and_then(|v| v.checked_mul(hd))
                .and_then(|v| v.checked_mul(core::mem::size_of::<u16>()))
                .ok_or_else(|| "grown Qwen35 KV cache byte size overflow".to_string())?;
            let mut replacements = Vec::new();
            for (idx, st) in self.layer_states.iter().enumerate() {
                if matches!(st, Qwen35LayerState::FullAttn(_)) {
                    let nk = alloc_shared_buffer(&self.shared.device, new_bytes.max(16))
                        .map_err(|e| format!("alloc grown Qwen35 k_cache: {e}"))?;
                    let nv = alloc_shared_buffer(&self.shared.device, new_bytes.max(16))
                        .map_err(|e| format!("alloc grown Qwen35 v_cache: {e}"))?;
                    replacements.push((idx, nk, nv));
                }
            }
            let active = self.kv_high_water_pos.min(old_cap);
            if active > 0 && !replacements.is_empty() {
                let copy_bytes = active * hd * core::mem::size_of::<u16>();
                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
                // SAFETY: Valid MTLCommandBuffer returning autoreleased blit encoder.
                let blit: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
                let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;
                for (idx, nk, nv) in &replacements {
                    if let Qwen35LayerState::FullAttn(fa) = &self.layer_states[*idx] {
                        for kvh in 0..n_kvh {
                            let src_off = kvh * old_cap * hd * core::mem::size_of::<u16>();
                            let dst_off = kvh * new_cap * hd * core::mem::size_of::<u16>();
                            // SAFETY: Blit ranges are strictly within old/new KV buffers.
                            unsafe {
                                let _: () = msg_send![
                                    &*blit,
                                    copyFromBuffer: &*fa.k_cache,
                                    sourceOffset: src_off,
                                    toBuffer: &**nk,
                                    destinationOffset: dst_off,
                                    size: copy_bytes
                                ];
                                let _: () = msg_send![
                                    &*blit,
                                    copyFromBuffer: &*fa.v_cache,
                                    sourceOffset: src_off,
                                    toBuffer: &**nv,
                                    destinationOffset: dst_off,
                                    size: copy_bytes
                                ];
                            }
                        }
                    }
                }
                // SAFETY: Ends active blit encoder.
                unsafe {
                    let _: () = msg_send![&*blit, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf)
                    .map_err(|e| format!("Qwen35 KV growth blit failed: {e}"))?;
            }
            for (idx, nk, nv) in replacements {
                if let Qwen35LayerState::FullAttn(fa) = &mut self.layer_states[idx] {
                    fa.k_cache = nk;
                    fa.v_cache = nv;
                    fa.kv_cache_bytes = new_bytes;
                }
            }
            self.kv_cap = new_cap;
            Ok(())
        }

        pub(crate) fn total_kv_cache_bytes(&self) -> usize {
            self.layer_states
                .iter()
                .map(|st| match st {
                    Qwen35LayerState::FullAttn(fa) => 2 * fa.kv_cache_bytes,
                    Qwen35LayerState::DeltaNet(_) => 0,
                })
                .sum()
        }

        pub(crate) fn reset_state(&mut self) {
            let c = &self.shared.config;
            let active_tokens = self.kv_high_water_pos.min(self.kv_cap);
            let head_stride_bytes =
                self.kv_cap * c.full_attn_head_dim * core::mem::size_of::<u16>();
            let active_head_bytes =
                active_tokens * c.full_attn_head_dim * core::mem::size_of::<u16>();

            for st in &self.layer_states {
                match st {
                    Qwen35LayerState::DeltaNet(dn) => {
                        zero_shared_buffer(&dn.conv_hist, dn.conv_hist_bytes);
                        zero_shared_buffer(&dn.state, dn.state_bytes);
                    }
                    Qwen35LayerState::FullAttn(fa) => {
                        if active_head_bytes > 0 {
                            for kvh in 0..c.full_attn_kv_heads {
                                let off = kvh * head_stride_bytes;
                                // SAFETY: `off + active_head_bytes <= fa.kv_cache_bytes`.
                                unsafe {
                                    core::ptr::write_bytes(
                                        fa.k_cache.contents().as_ptr().cast::<u8>().add(off),
                                        0,
                                        active_head_bytes,
                                    );
                                    core::ptr::write_bytes(
                                        fa.v_cache.contents().as_ptr().cast::<u8>().add(off),
                                        0,
                                        active_head_bytes,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            self.conv_step = 0;
            self.kv_high_water_pos = 0;
        }

        /// Dispatches `Out[m, rows] = X[m, cols] @ W^T` using vectorized K-Quant GEMVs (`m = 1`),
        /// Metal 4 NAX / `simdgroup_half8x8` batched GEMMs (`m >= 4`), or per-token offset GEMV
        /// fallback (`m in 2..=3` or non-K-Quant matrices like synthetic `F32` test weights).
        pub(super) fn encode_quant_mat(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &GpuQuantMatrix,
            out: &ProtocolObject<dyn MTLBuffer>,
            m: usize,
        ) {
            let psos = &self.shared.psos;
            let blocks = w.cols / w.kind.block_elems();
            let kq_p = [w.cols as u32, w.rows as u32, blocks as u32, m as u32];
            let kq_ptr = core::ptr::from_ref(&kq_p).cast::<c_void>();

            // Fast vectorized M=1 K-Quant / Q8_0 GEMV path
            if m == 1 {
                let fast_pso = match w.kind {
                    Qwen4QuantKind::Q4K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q4_k_fast),
                    Qwen4QuantKind::Q5K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q5_k_fast),
                    Qwen4QuantKind::Q6K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q6_k_fast),
                    Qwen4QuantKind::Q8_0 if w.cols % 32 == 0 => Some(&psos.kq.gemv_q8_0_fast),
                    _ => None,
                };
                if let Some(pso) = fast_pso {
                    encode_dispatch(
                        encoder,
                        pso,
                        &[x, &w.buf, out],
                        Some((kq_ptr, 16, 3)),
                        mtl_sz(w.rows.div_ceil(4), 1),
                        mtl_sz(32, 2),
                    );
                    return;
                }
            }

            // Dual-path Metal 4 NAX / simdgroup_half8x8 batched GEMM for m >= 4
            if m >= 4 {
                if w.cols % 256 == 0 {
                    let kq_pair = match w.kind {
                        Qwen4QuantKind::Q4K => Some((&psos.kq.gemm32_q4_k, &psos.kq.gemm64_q4_k)),
                        Qwen4QuantKind::Q5K => Some((&psos.kq.gemm32_q5_k, &psos.kq.gemm64_q5_k)),
                        Qwen4QuantKind::Q6K => Some((&psos.kq.gemm32_q6_k, &psos.kq.gemm64_q6_k)),
                        _ => None,
                    };
                    if let Some((pso32, pso64)) = kq_pair {
                        let (pso, gy) = if m <= 32 || (w.rows <= 4096 && m <= 96) {
                            (pso32, m.div_ceil(32))
                        } else {
                            (pso64, m.div_ceil(64))
                        };
                        encode_dispatch(
                            encoder,
                            pso,
                            &[x, &w.buf, out],
                            Some((kq_ptr, 16, 3)),
                            mtl_sz(w.rows.div_ceil(32), gy),
                            mtl_sz(128, 1),
                        );
                        return;
                    }
                }
                if w.kind == Qwen4QuantKind::Q8_0 && w.cols % 32 == 0 {
                    encode_dispatch(
                        encoder,
                        &psos.kq.gemm32_q8_0,
                        &[x, &w.buf, out],
                        Some((kq_ptr, 16, 3)),
                        mtl_sz(w.rows.div_ceil(32), m.div_ceil(32)),
                        mtl_sz(128, 1),
                    );
                    return;
                }
            }

            // Fallback (m in 1..=3 or F32/IQ4/Q3K/Q2K): fast K-Quant GEMV when eligible, else base
            let fast_m1 = match w.kind {
                Qwen4QuantKind::Q4K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q4_k_fast),
                Qwen4QuantKind::Q5K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q5_k_fast),
                Qwen4QuantKind::Q6K if w.cols % 256 == 0 => Some(&psos.kq.gemv_q6_k_fast),
                Qwen4QuantKind::Q8_0 if w.cols % 32 == 0 => Some(&psos.kq.gemv_q8_0_fast),
                _ => None,
            };
            let base_p = Q4rGemvParams {
                in_dim: w.cols as u32,
                out_dim: w.rows as u32,
                blocks_per_row: blocks as u32,
                _pad: 0,
            };
            let tg_h = match w.kind {
                Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 | Qwen4QuantKind::Q5K => 2,
                _ => 4,
            };
            let (pso, p_ptr, p_len, tg): (
                &ProtocolObject<dyn MTLComputePipelineState>,
                *const c_void,
                usize,
                MtlSize,
            ) = if let Some(fp) = fast_m1 {
                (&**fp, kq_ptr, 16, mtl_sz(32, 2))
            } else if w.kind == Qwen4QuantKind::Q4_0 {
                (
                    &*psos.gemv_q4_0,
                    core::ptr::from_ref(&base_p).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    mtl_sz(32, 2),
                )
            } else {
                (
                    psos.gemv.get(w.kind),
                    core::ptr::from_ref(&base_p).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    mtl_sz(32, tg_h),
                )
            };
            let x_stride = w.cols * core::mem::size_of::<f32>();
            let o_stride = w.rows * core::mem::size_of::<f32>();
            for t in 0..m {
                encode_dispatch_off(
                    encoder,
                    pso,
                    &[(x, t * x_stride), (&*w.buf, 0), (out, t * o_stride)],
                    Some((p_ptr, p_len, 3)),
                    mtl_sz(w.rows.div_ceil(4), 1),
                    tg,
                );
            }
        }

        pub(super) fn encode_rmsnorm(
            &self,
            encoder: &AnyObject,
            input: &ProtocolObject<dyn MTLBuffer>,
            weight: &ProtocolObject<dyn MTLBuffer>,
            out: &ProtocolObject<dyn MTLBuffer>,
            m: usize,
        ) {
            let p = Q35NormParams {
                hidden_size: self.shared.config.hidden_size as u32,
                m_tokens: m as u32,
                eps: self.shared.config.rms_eps,
                _pad: 0,
            };
            encode_dispatch(
                encoder,
                &self.shared.psos.rmsnorm_m,
                &[input, weight, out],
                Some((
                    core::ptr::from_ref(&p).cast::<c_void>(),
                    core::mem::size_of::<Q35NormParams>(),
                    3,
                )),
                mtl_sz(m, 1),
                mtl_sz(256, 1),
            );
        }

        pub(super) fn encode_res_add_next_norm(
            &self,
            encoder: &AnyObject,
            next_norm_w: &ProtocolObject<dyn MTLBuffer>,
            m: usize,
        ) {
            let p = Q35NormParams {
                hidden_size: self.shared.config.hidden_size as u32,
                m_tokens: m as u32,
                eps: self.shared.config.rms_eps,
                _pad: 0,
            };
            encode_dispatch(
                encoder,
                &self.shared.psos.res_add_next_norm_m,
                &[
                    &self.scratch.hidden,
                    &self.scratch.block_out,
                    next_norm_w,
                    &self.scratch.cur,
                ],
                Some((
                    core::ptr::from_ref(&p).cast::<c_void>(),
                    core::mem::size_of::<Q35NormParams>(),
                    4,
                )),
                mtl_sz(m, 1),
                mtl_sz(256, 1),
            );
        }

        pub(super) fn encode_residual_add(&self, encoder: &AnyObject, m: usize) {
            let count = m * self.shared.config.hidden_size;
            let p = Q35VecParams {
                count: count as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.shared.psos.residual_add_m,
                &[&self.scratch.hidden, &self.scratch.block_out],
                Some((
                    core::ptr::from_ref(&p).cast::<c_void>(),
                    core::mem::size_of::<Q35VecParams>(),
                    2,
                )),
                mtl_sz(count.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }

        fn encode_deltanet(
            &self,
            encoder: &AnyObject,
            dn: &GpuQwen35DeltaNetWeights,
            st: &Qwen35DeltaNetState,
            conv_step: usize,
            m: usize,
        ) {
            let c = &self.shared.config;
            let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
            let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;

            self.encode_quant_mat(encoder, &self.scratch.cur, &dn.qkv, &self.scratch.dn_qkv, m);
            if let Some(gate) = &dn.gate {
                self.encode_quant_mat(encoder, &self.scratch.cur, gate, &self.scratch.dn_z, m);
            }
            self.encode_quant_mat(
                encoder,
                &self.scratch.cur,
                &dn.beta_alpha,
                &self.scratch.dn_ba,
                m,
            );

            let hist_steps = c.deltanet_conv_kernel.saturating_sub(1);
            let conv_params = Q35ConvMParams {
                channels: conv_ch as u32,
                in_stride: dn.qkv.rows as u32,
                kernel_size: c.deltanet_conv_kernel as u32,
                hist_steps: hist_steps as u32,
                step_idx: conv_step as u32,
                m_tokens: m as u32,
                _pad0: 0,
                _pad1: 0,
            };
            encode_dispatch(
                encoder,
                &self.shared.psos.conv1d_silu_m,
                &[
                    &self.scratch.dn_qkv,
                    &dn.conv1d,
                    &st.conv_hist,
                    &self.scratch.dn_qkv_conv,
                ],
                Some((
                    core::ptr::from_ref(&conv_params).cast::<c_void>(),
                    core::mem::size_of::<Q35ConvMParams>(),
                    4,
                )),
                mtl_sz(conv_ch.div_ceil(256), 1),
                mtl_sz(256, 1),
            );

            let (z_buf, z_stride, z_offset) = if dn.gate.is_some() {
                (&self.scratch.dn_z, v_total as u32, 0_u32)
            } else {
                (&self.scratch.dn_qkv, dn.qkv.rows as u32, conv_ch as u32)
            };
            let flags =
                u32::from(c.deltanet_silu_gate) | (u32::from(c.deltanet_grouped_k_heads) << 1);
            let dn_params = Q35DeltaNetMParams {
                num_k_heads: c.deltanet_num_k_heads as u32,
                num_v_heads: c.deltanet_num_v_heads as u32,
                k_dim: c.deltanet_k_dim as u32,
                v_dim: c.deltanet_v_dim as u32,
                z_stride,
                z_offset,
                flags,
                m_tokens: m as u32,
                eps: c.rms_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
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
                &self.shared.psos.deltanet_fused_m,
                &[
                    &self.scratch.dn_qkv_conv,
                    z_buf,
                    &self.scratch.dn_ba,
                    &dn.ssm_a,
                    &dn.dt_bias,
                    &dn.ssm_norm,
                    &st.state,
                    &self.scratch.dn_out,
                ],
                Some((
                    core::ptr::from_ref(&dn_params).cast::<c_void>(),
                    core::mem::size_of::<Q35DeltaNetMParams>(),
                    8,
                )),
                mtl_sz(c.deltanet_num_v_heads, 1),
                mtl_sz(tg_width, 1),
            );

            self.encode_quant_mat(
                encoder,
                &self.scratch.dn_out,
                &dn.ssm_out,
                &self.scratch.block_out,
                m,
            );
        }

        fn encode_full_attn(
            &self,
            encoder: &AnyObject,
            fa: &GpuQwen35FullAttnWeights,
            st: &Qwen35FullAttnState,
            pos0: usize,
            m: usize,
        ) {
            let c = &self.shared.config;
            let psos = &self.shared.psos;
            self.encode_quant_mat(
                encoder,
                &self.scratch.cur,
                &fa.wq,
                &self.scratch.gqa_q_full,
                m,
            );
            self.encode_quant_mat(
                encoder,
                &self.scratch.cur,
                &fa.wk,
                &self.scratch.gqa_k_cur,
                m,
            );
            self.encode_quant_mat(
                encoder,
                &self.scratch.cur,
                &fa.wv,
                &self.scratch.gqa_v_cur,
                m,
            );

            let q35_gqa_p = Q35GqaMParams {
                num_q_heads: c.full_attn_heads as u32,
                num_kv_heads: c.full_attn_kv_heads as u32,
                head_dim: c.full_attn_head_dim as u32,
                rotary_dim: c.partial_rotary_dim as u32,
                pos0: pos0 as u32,
                max_seq_len: self.kv_cap as u32,
                fused_q_gate: u32::from(fa.fused_q_gate),
                rope_neox: u32::from(c.rope_neox),
                m_tokens: m as u32,
                eps: c.rms_eps,
                rope_theta: c.rope_theta,
                _pad: 0,
            };
            let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
            encode_dispatch(
                encoder,
                &psos.gqa_qknorm_rope_kv_m,
                &[
                    &self.scratch.gqa_q_full,
                    &self.scratch.gqa_k_cur,
                    &self.scratch.gqa_v_cur,
                    &fa.q_norm,
                    &fa.k_norm,
                    &self.scratch.gqa_q_rot,
                    &self.scratch.gqa_q_gate,
                    &st.k_cache,
                    &st.v_cache,
                ],
                Some((
                    core::ptr::from_ref(&q35_gqa_p).cast::<c_void>(),
                    core::mem::size_of::<Q35GqaMParams>(),
                    9,
                )),
                mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, m),
                mtl_sz(qk_tg, 1),
            );

            if m == 1 && pos0 >= 256 {
                let q_total = c.full_attn_heads * c.full_attn_head_dim;
                let sp_p = Q4mGqaMTokParams {
                    num_q_heads: c.full_attn_heads as u32,
                    num_kv_heads: c.full_attn_kv_heads as u32,
                    head_dim: c.full_attn_head_dim as u32,
                    rotary_dim: c.partial_rotary_dim as u32,
                    pos0: pos0 as u32,
                    max_seq_len: self.kv_cap as u32,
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
                        &psos.gqa_splitkv_grouped_stage1,
                        c.full_attn_kv_heads * g.div_ceil(8),
                        256,
                    )
                } else {
                    (&psos.gqa_splitkv_stage1, c.full_attn_heads, 128)
                };
                encode_dispatch(
                    encoder,
                    s1_pso,
                    &[
                        &self.scratch.gqa_q_rot,
                        &st.k_cache,
                        &st.v_cache,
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
                encode_dispatch(
                    encoder,
                    &psos.gqa_splitkv_reduce,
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
            } else if m == 1 {
                let gqa_p = Q4aGqaParams {
                    num_q_heads: c.full_attn_heads as u32,
                    num_kv_heads: c.full_attn_kv_heads as u32,
                    head_dim: c.full_attn_head_dim as u32,
                    rotary_dim: c.partial_rotary_dim as u32,
                    pos: pos0 as u32,
                    max_seq_len: self.kv_cap as u32,
                    fused_q_gate: u32::from(fa.fused_q_gate),
                    eps: c.rms_eps,
                    rope_theta: c.rope_theta,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    encoder,
                    &psos.gqa_decode_attn,
                    &[
                        &self.scratch.gqa_q_rot,
                        &self.scratch.gqa_q_gate,
                        &st.k_cache,
                        &st.v_cache,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((
                        core::ptr::from_ref(&gqa_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aGqaParams>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_heads, 1),
                    mtl_sz(128, 1),
                );
            } else {
                encode_dispatch(
                    encoder,
                    &psos.gqa_prefill_attn_m,
                    &[
                        &self.scratch.gqa_q_rot,
                        &self.scratch.gqa_q_gate,
                        &st.k_cache,
                        &st.v_cache,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((
                        core::ptr::from_ref(&q35_gqa_p).cast::<c_void>(),
                        core::mem::size_of::<Q35GqaMParams>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_heads, m),
                    mtl_sz(128, 1),
                );
            }

            self.encode_quant_mat(
                encoder,
                &self.scratch.gqa_ctx,
                &fa.wo,
                &self.scratch.block_out,
                m,
            );
        }

        pub(super) fn encode_dense_ffn(
            &self,
            encoder: &AnyObject,
            ffn: &GpuQwen35DenseFfn,
            m: usize,
        ) {
            let psos = &self.shared.psos;
            let swiglu_bit = 0x8000_0000_u32;
            let fused_q4k = ffn.gate.kind == Qwen4QuantKind::Q4K
                && ffn.up.kind == Qwen4QuantKind::Q4K
                && ffn.gate.cols % 256 == 0;

            if m == 1 && fused_q4k {
                let p = [
                    ffn.gate.cols as u32,
                    ffn.gate.rows as u32,
                    (ffn.gate.cols / 256) as u32,
                    1_u32 | swiglu_bit,
                ];
                encode_dispatch(
                    encoder,
                    &psos.kq.ffn_geglu_q4_k_fast,
                    &[
                        &self.scratch.cur,
                        &ffn.gate.buf,
                        &ffn.up.buf,
                        &self.scratch.ffn_hidden,
                    ],
                    Some((core::ptr::from_ref(&p).cast::<c_void>(), 16, 4)),
                    mtl_sz(ffn.gate.rows.div_ceil(2), 1),
                    mtl_sz(32, 2),
                );
            } else if m >= 4 && fused_q4k {
                let p = [
                    ffn.gate.cols as u32,
                    ffn.gate.rows as u32,
                    (ffn.gate.cols / 256) as u32,
                    (m as u32) | swiglu_bit,
                ];
                let (pso, gy) = if m <= 32 {
                    (&psos.kq.ffn_geglu_gemm32_q4_k, m.div_ceil(32))
                } else {
                    (&psos.kq.ffn_geglu_gemm64_q4_k, m.div_ceil(64))
                };
                encode_dispatch(
                    encoder,
                    pso,
                    &[
                        &self.scratch.cur,
                        &ffn.gate.buf,
                        &ffn.up.buf,
                        &self.scratch.ffn_hidden,
                    ],
                    Some((core::ptr::from_ref(&p).cast::<c_void>(), 16, 4)),
                    mtl_sz(ffn.gate.rows.div_ceil(32), gy),
                    mtl_sz(128, 1),
                );
            } else {
                self.encode_quant_mat(
                    encoder,
                    &self.scratch.cur,
                    &ffn.gate,
                    &self.scratch.ffn_gate_out,
                    m,
                );
                self.encode_quant_mat(
                    encoder,
                    &self.scratch.cur,
                    &ffn.up,
                    &self.scratch.ffn_up_out,
                    m,
                );
                let total = m * self.shared.config.ffn_dim;
                let vec_p = Q35VecParams {
                    count: total as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    encoder,
                    &psos.swiglu_mul_m,
                    &[
                        &self.scratch.ffn_gate_out,
                        &self.scratch.ffn_up_out,
                        &self.scratch.ffn_hidden,
                    ],
                    Some((
                        core::ptr::from_ref(&vec_p).cast::<c_void>(),
                        core::mem::size_of::<Q35VecParams>(),
                        3,
                    )),
                    mtl_sz(total.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
            }

            self.encode_quant_mat(
                encoder,
                &self.scratch.ffn_hidden,
                &ffn.down,
                &self.scratch.block_out,
                m,
            );
        }

        fn encode_decoder_layers(
            &self,
            encoder: &AnyObject,
            pos0: usize,
            conv_step: usize,
            m: usize,
            compute_final_norm: bool,
        ) {
            let layers = &self.shared.layers;
            let n = layers.len();
            if n == 0 {
                return;
            }
            self.encode_rmsnorm(
                encoder,
                &self.scratch.hidden,
                &layers[0].attn_norm,
                &self.scratch.cur,
                m,
            );
            for (l, (layer, state)) in layers.iter().zip(self.layer_states.iter()).enumerate() {
                match (&layer.attn, state) {
                    (GpuQwen35AttnWeights::DeltaNet(dn), Qwen35LayerState::DeltaNet(st)) => {
                        self.encode_deltanet(encoder, dn, st, conv_step, m);
                    }
                    (GpuQwen35AttnWeights::FullAttn(fa), Qwen35LayerState::FullAttn(st)) => {
                        self.encode_full_attn(encoder, fa, st, pos0, m);
                    }
                    _ => {}
                }
                self.encode_res_add_next_norm(encoder, &layer.ffn_norm, m);
                self.encode_dense_ffn(encoder, &layer.ffn, m);
                if l + 1 < n {
                    self.encode_res_add_next_norm(encoder, &layers[l + 1].attn_norm, m);
                } else if compute_final_norm {
                    self.encode_res_add_next_norm(encoder, &self.shared.output_norm, m);
                } else {
                    self.encode_residual_add(encoder, m);
                }
            }
        }

        fn run_step(
            &mut self,
            token_embd: &[f32],
            pos: usize,
            prefill_only: bool,
            run_argmax: bool,
        ) -> Result<(), String> {
            let c = &self.shared.config;
            if token_embd.len() != c.hidden_size {
                return Err(format!(
                    "token_embd len ({}) does not match hidden_size ({})",
                    token_embd.len(),
                    c.hidden_size
                ));
            }
            if pos >= c.max_seq_len {
                return Err(format!(
                    "pos ({pos}) exceeds max_seq_len ({})",
                    c.max_seq_len
                ));
            }
            self.ensure_kv_capacity(pos + 1)?;
            let vocab_size = self.shared.config.vocab_size;
            write_shared_f32(&self.scratch.hidden, token_embd);

            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: Serial compute encoder eliminates per-dispatch GPU memory barriers.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            self.encode_decoder_layers(&encoder, pos, self.conv_step, 1, !prefill_only);

            if !prefill_only {
                self.encode_quant_mat(
                    &encoder,
                    &self.scratch.cur,
                    &self.shared.output_weight,
                    &self.scratch.logits,
                    1,
                );
                if run_argmax {
                    let vocab_p = Q4aVecParams {
                        count: vocab_size as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    encode_dispatch(
                        &encoder,
                        &self.shared.psos.argmax_stage1,
                        &[
                            &self.scratch.logits,
                            &self.scratch.argmax_s1_vals,
                            &self.scratch.argmax_s1_idxs,
                        ],
                        Some((
                            core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                            core::mem::size_of::<Q4aVecParams>(),
                            3,
                        )),
                        mtl_sz(256, 1),
                        mtl_sz(256, 1),
                    );
                    encode_dispatch(
                        &encoder,
                        &self.shared.psos.argmax_stage2,
                        &[
                            &self.scratch.argmax_s1_vals,
                            &self.scratch.argmax_s1_idxs,
                            &self.scratch.argmax_out,
                        ],
                        None,
                        mtl_sz(1, 1),
                        mtl_sz(256, 1),
                    );
                }
            }

            // SAFETY: Ends the single compute command encoder for this command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("Metal Qwen35 dense command buffer failed: {e}"))?;
            self.conv_step = self.conv_step.saturating_add(1);
            if pos + 1 > self.kv_high_water_pos {
                self.kv_high_water_pos = pos + 1;
            }
            Ok(())
        }

        pub(crate) fn step_token_argmax(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<u32, String> {
            self.run_step(token_embd, pos, false, true)?;
            read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read Qwen35 argmax scalar: {e}"))
        }

        pub(crate) fn step_token_logits(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<Vec<f32>, String> {
            self.run_step(token_embd, pos, false, false)?;
            read_shared_output_buffer(&self.scratch.logits, self.shared.config.vocab_size)
                .map_err(|e| format!("read Qwen35 logits buffer: {e}"))
        }

        pub(crate) fn step_token_prefill_only(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<(), String> {
            self.run_step(token_embd, pos, true, false)
        }

        pub(crate) fn prefill_tokens_batch(
            &mut self,
            token_embds: &[&[f32]],
            start_pos: usize,
        ) -> Result<(), String> {
            let n_tokens = token_embds.len();
            if n_tokens == 0 {
                return Ok(());
            }
            let hidden = self.shared.config.hidden_size;
            if start_pos.saturating_add(n_tokens) > self.shared.config.max_seq_len {
                return Err(format!(
                    "start_pos ({start_pos}) + n_tokens ({n_tokens}) exceeds max_seq_len ({})",
                    self.shared.config.max_seq_len
                ));
            }
            self.ensure_kv_capacity(start_pos + n_tokens)?;
            for (i, tok) in token_embds.iter().enumerate() {
                if tok.len() != hidden {
                    return Err(format!(
                        "token_embds[{i}] len ({}) != hidden_size ({hidden})",
                        tok.len()
                    ));
                }
            }

            let mut offset = 0_usize;
            while offset < n_tokens {
                let chunk_len = (n_tokens - offset).min(Q35_PREFILL_CHUNK);
                for t in 0..chunk_len {
                    write_shared_f32_at(&self.scratch.hidden, t * hidden, token_embds[offset + t]);
                }

                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
                // SAFETY: Single serial compute encoder executing full batched chunk.
                let encoder: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
                let encoder = encoder.ok_or_else(|| {
                    "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
                })?;

                self.encode_decoder_layers(
                    &encoder,
                    start_pos + offset,
                    self.conv_step,
                    chunk_len,
                    false,
                );

                // SAFETY: Ends the compute encoder for this chunk.
                unsafe {
                    let _: () = msg_send![&*encoder, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf)
                    .map_err(|e| format!("Metal Qwen35 batch prefill failed: {e}"))?;
                self.conv_step = self.conv_step.saturating_add(chunk_len);
                let end_pos = start_pos + offset + chunk_len;
                if end_pos > self.kv_high_water_pos {
                    self.kv_high_water_pos = end_pos;
                }
                offset += chunk_len;
            }
            Ok(())
        }
    }

    fn alloc_dummy_mat(device: &ProtocolObject<dyn MTLDevice>) -> Result<GpuQuantMatrix, String> {
        Ok(GpuQuantMatrix {
            buf: alloc_zeroed_buf(device, 16)?,
            rows: 1,
            cols: 1,
            kind: Qwen4QuantKind::F32,
        })
    }

    fn alloc_dummy_scratch(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Qwen4ScratchBuffers, String> {
        let b = || alloc_zeroed_buf(device, 16);
        Ok(Qwen4ScratchBuffers {
            token_embd: b()?,
            ple_emb: b()?,
            res_hc: b()?,
            hc_xn: b()?,
            hc_lo_inject: b()?,
            hc_lo_silu: b()?,
            hc_inject: b()?,
            hc_gate: b()?,
            cur: b()?,
            block_out: b()?,
            ple_key_out: b()?,
            ple_val_out: b()?,
            ple_gated: b()?,
            ple_normed: b()?,
            dn_qkv_z: b()?,
            dn_qkv_conv: b()?,
            dn_ba: b()?,
            dn_out: b()?,
            gqa_q_full: b()?,
            gqa_k_cur: b()?,
            gqa_v_cur: b()?,
            gqa_q_rot: b()?,
            gqa_q_gate: b()?,
            gqa_ctx: b()?,
            gqa_split_m: b()?,
            gqa_split_l: b()?,
            gqa_split_o: b()?,
            moe_router_logits: b()?,
            moe_top_ids: b()?,
            moe_top_weights: b()?,
            moe_hidden: b()?,
            moe_up_tmp: b()?,
            shexp_gate_out: b()?,
            shexp_up_out: b()?,
            shexp_hidden: b()?,
            shexp_out: b()?,
            logits: b()?,
            argmax_s1_vals: b()?,
            argmax_s1_idxs: b()?,
            argmax_out: b()?,
        })
    }

    fn compile_dummy_base_psos(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Qwen4Pipelines, String> {
        let quant_lib = compile_library(device, MSL_QWEN4_QUANT_KERNELS)
            .map_err(|e| format!("compile Qwen4 quant MSL: {e}"))?;
        let q4_lib = compile_library(device, MSL_QWEN4_Q4_KERNELS)
            .map_err(|e| format!("compile Qwen4 Q4_0 MSL: {e}"))?;
        let arch_lib = compile_library(device, MSL_QWEN4_ARCH_KERNELS)
            .map_err(|e| format!("compile Qwen4 arch MSL: {e}"))?;
        let tok2_lib = compile_library(device, MSL_QWEN4_2TOK_KERNELS)
            .map_err(|e| format!("compile Qwen4 2-tok MSL: {e}"))?;
        let p = |lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>, name: &str| {
            pipeline_from_library(device, lib, name).map_err(|e| format!("compile PSO {name}: {e}"))
        };
        Ok(Qwen4Pipelines {
            gemv: QuantPsoTable::load(device, &quant_lib, "tv_q4r_gemv")?,
            gemv_q4_0: p(&q4_lib, "tv_q4r_gemv_q4_0")?,
            shexp_gate_up_q8_0: p(&quant_lib, "tv_q4r_shexp_gate_up_swiglu_q8_0")?,
            shexp_gate_up_q4_0: p(&q4_lib, "tv_q4r_shexp_gate_up_swiglu_q4_0")?,
            hc_down_silu_q8_0: p(&quant_lib, "tv_q4r_hc_down_inject_silu_q8_0")?,
            hc_down_silu_q4_0: p(&q4_lib, "tv_q4r_hc_down_inject_silu_q4_0")?,
            hc_up_mix_q8_0: p(&quant_lib, "tv_q4r_hc_up_mix_reduce_q8_0")?,
            hc_up_mix_q4_0: p(&q4_lib, "tv_q4r_hc_up_mix_reduce_q4_0")?,
            gemv_q8_0_hc_combine: p(&quant_lib, "tv_q4r_gemv_q8_0_hc_combine")?,
            gemv_q4_0_hc_combine: p(&q4_lib, "tv_q4r_gemv_q4_0_hc_combine")?,
            shexp_down_ffn_combine_q8_0: p(&quant_lib, "tv_q4r_shexp_down_ffn_combine_q8_0")?,
            shexp_down_ffn_combine_q4_0: p(&q4_lib, "tv_q4r_shexp_down_ffn_combine_q4_0")?,
            moe_gate_up: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_gate_up_swiglu")?,
            moe_proj: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_proj")?,
            moe_down: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_down_sum")?,
            broadcast_hc: p(&arch_lib, "tv_q4r_broadcast_hc")?,
            load_batch_token: p(&arch_lib, "tv_q4r_load_batch_token")?,
            hc_grouped_rmsnorm: p(&arch_lib, "tv_q4r_hc_grouped_rmsnorm")?,
            hc_scale_silu: p(&arch_lib, "tv_q4r_hc_scale_silu")?,
            hc_mix_reduce: p(&arch_lib, "tv_q4r_hc_mix_reduce")?,
            hc_combine_add: p(&arch_lib, "tv_q4r_hc_combine_add")?,
            ple_gate_and_norm: p(&arch_lib, "tv_q4r_ple_gate_and_norm")?,
            ple_dilated_conv_add: p(&arch_lib, "tv_q4r_ple_dilated_conv_add")?,
            deltanet_conv1d_silu: p(&arch_lib, "tv_q4r_deltanet_conv1d_silu")?,
            deltanet_fused_step: p(&arch_lib, "tv_q4r_deltanet_fused_step_norm_gate")?,
            gqa_qknorm_rope_kv: p(&arch_lib, "tv_q4r_gqa_qknorm_rope_kv_store")?,
            gqa_decode_attn: p(&arch_lib, "tv_q4r_gqa_decode_attn_gated")?,
            gqa_splitkv_stage1: p(&tok2_lib, "tv_q4m_gqa_splitkv_stage1")?,
            gqa_splitkv_grouped_stage1: p(&tok2_lib, "tv_q4m_gqa_splitkv_grouped_stage1")?,
            gqa_splitkv_reduce: p(&tok2_lib, "tv_q4m_gqa_splitkv_reduce")?,
            moe_router_topk: p(&arch_lib, "tv_q4r_moe_router_softmax_topk")?,
            swiglu_mul: p(&arch_lib, "tv_q4r_swiglu_mul")?,
            shexp_gated_add: p(&arch_lib, "tv_q4r_shexp_gated_add")?,
            argmax_stage1: p(&arch_lib, "tv_q4r_argmax_stage1")?,
            argmax_stage2: p(&arch_lib, "tv_q4r_argmax_stage2")?,
        })
    }

    /// Zero-overhead cloneable factory creating concurrent Qwen3.5 dense slots sharing all
    /// read-only GPU weights and compiled Metal 4 NAX pipelines zero-copy.
    #[derive(Clone)]
    pub struct Qwen35SlotFactory {
        shared: Arc<Qwen35SharedWeights>,
        config: Qwen4ResidentConfig,
        psos: Qwen4Pipelines,
    }

    // SAFETY: `Qwen35SlotFactory` holds only immutable shared weights, device, and PSOs.
    unsafe impl Send for Qwen35SlotFactory {}
    unsafe impl Sync for Qwen35SlotFactory {}

    impl Qwen35SlotFactory {
        pub fn create_slot(&self) -> Result<MetalResidentQwen4Session, String> {
            let device = self.shared.device.clone();
            let rt_queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let (layer_states, rt_scratch, kv_cap) = alloc_q35_slot_state(&self.shared)?;
            let runtime = Qwen35DenseRuntime {
                shared: Arc::clone(&self.shared),
                queue: rt_queue,
                layer_states,
                scratch: rt_scratch,
                conv_step: 0,
                kv_cap,
                kv_high_water_pos: 0,
            };
            let sess_queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let output_hc = GpuHcWeights {
                norm: alloc_zeroed_buf(&device, 16)?,
                down_inject: alloc_dummy_mat(&device)?,
                up: alloc_dummy_mat(&device)?,
            };
            let output_weight = alloc_dummy_mat(&device)?;
            let scratch = alloc_dummy_scratch(&device)?;
            Ok(MetalResidentQwen4Session {
                device,
                queue: sess_queue,
                config: self.config.clone(),
                ple_in_dim: 0,
                psos: self.psos.clone(),
                kv_mode: KvStorageMode::Fp16,
                quant_kv_psos: None,
                layers: Vec::new(),
                output_hc,
                output_weight,
                scratch,
                batch_token_staging: None,
                batch_ple_staging: None,
                conv_step: 0,
                mtp: None,
                prefill16: None,
                qwen35_dense: Some(runtime),
            })
        }
    }

    impl MetalResidentQwen4Session {
        /// Uploads a single-stream dense-FFN Qwen3.5 hybrid model directly into Apple Silicon
        /// unified memory inside `MetalResidentQwen4Session`.
        pub fn new_qwen35_dense(upload: Qwen35DenseModelUpload) -> Result<Self, String> {
            let dc = upload.config.clone();
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let runtime = Qwen35DenseRuntime::new(device.clone(), queue.clone(), upload)?;
            let psos = compile_dummy_base_psos(&device)?;
            let output_hc = GpuHcWeights {
                norm: alloc_zeroed_buf(&device, 16)?,
                down_inject: alloc_dummy_mat(&device)?,
                up: alloc_dummy_mat(&device)?,
            };
            let output_weight = alloc_dummy_mat(&device)?;
            let scratch = alloc_dummy_scratch(&device)?;
            let config = Qwen4ResidentConfig {
                num_layers: dc.num_layers,
                hidden_size: dc.hidden_size,
                hc_count: 1,
                hc_low_rank: 0,
                vocab_size: dc.vocab_size,
                max_seq_len: dc.max_seq_len,
                rms_eps: dc.rms_eps,
                rope_theta: dc.rope_theta,
                partial_rotary_dim: dc.partial_rotary_dim,
                full_attn_heads: dc.full_attn_heads,
                full_attn_kv_heads: dc.full_attn_kv_heads,
                full_attn_head_dim: dc.full_attn_head_dim,
                deltanet_num_k_heads: dc.deltanet_num_k_heads,
                deltanet_num_v_heads: dc.deltanet_num_v_heads,
                deltanet_k_dim: dc.deltanet_k_dim,
                deltanet_v_dim: dc.deltanet_v_dim,
                deltanet_conv_kernel: dc.deltanet_conv_kernel,
                num_experts: 0,
                expert_top_k: 0,
                expert_ffn_dim: 0,
                shared_ffn_dim: dc.ffn_dim,
                ple_layer_idx: None,
                ple_conv_kernel: 0,
                ple_conv_dilation: 1,
            };
            Ok(Self {
                device,
                queue,
                config,
                ple_in_dim: 0,
                psos,
                kv_mode: KvStorageMode::Fp16,
                quant_kv_psos: None,
                layers: Vec::new(),
                output_hc,
                output_weight,
                scratch,
                batch_token_staging: None,
                batch_ple_staging: None,
                conv_step: 0,
                mtp: None,
                prefill16: None,
                qwen35_dense: Some(runtime),
            })
        }

        /// Returns a zero-overhead factory creating concurrent Qwen3.5 dense slots sharing all
        /// immutable GPU weights and compiled pipelines zero-copy.
        pub fn slot_factory_qwen35(&self) -> Result<Qwen35SlotFactory, String> {
            let rt = self
                .qwen35_dense
                .as_ref()
                .ok_or_else(|| "session is not in qwen35 dense mode".to_string())?;
            Ok(Qwen35SlotFactory {
                shared: Arc::clone(&rt.shared),
                config: self.config.clone(),
                psos: self.psos.clone(),
            })
        }

        /// Clones a concurrent Qwen3.5 dense slot sharing all immutable GPU weights and compiled
        /// pipelines zero-copy while allocating private DeltaNet states, KV caches, scratch
        /// workspace, and a dedicated `MTLCommandQueue`.
        pub fn clone_shared_qwen35_slot(&self) -> Result<Self, String> {
            self.slot_factory_qwen35()?.create_slot()
        }

        /// Returns `true` when this session runs in single-stream dense-FFN Qwen3.5 mode.
        #[must_use]
        pub const fn is_qwen35_dense(&self) -> bool {
            self.qwen35_dense.is_some()
        }

        /// Batched prefill for single-stream dense-FFN Qwen3.5 sessions (`Q35_PREFILL_CHUNK = 64`
        /// tokens per `MTLCommandBuffer` using Metal 4 NAX GEMMs + in-register DeltaNet).
        pub fn prefill_tokens_qwen35_dense(
            &mut self,
            token_embds: &[&[f32]],
            start_pos: usize,
        ) -> Result<(), String> {
            let rt = self
                .qwen35_dense
                .as_mut()
                .ok_or_else(|| "session is not in qwen35 dense mode".to_string())?;
            rt.prefill_tokens_batch(token_embds, start_pos)
        }
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_qwen35_batch_decode.rs"]
mod batch_decode;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) mod imp {
    use crate::metal_qwen4_resident::imp::MetalResidentQwen4Session;
    use crate::metal_qwen4_resident_types::{Qwen35DenseModelUpload, validate_qwen35_dense_upload};

    #[derive(Clone)]
    pub struct Qwen35SlotFactory;

    impl Qwen35SlotFactory {
        pub fn create_slot(&self) -> Result<MetalResidentQwen4Session, String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }
    }

    impl MetalResidentQwen4Session {
        pub fn new_qwen35_dense(upload: Qwen35DenseModelUpload) -> Result<Self, String> {
            validate_qwen35_dense_upload(&upload)?;
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        pub fn slot_factory_qwen35(&self) -> Result<Qwen35SlotFactory, String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        pub fn clone_shared_qwen35_slot(&self) -> Result<Self, String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        #[must_use]
        pub const fn is_qwen35_dense(&self) -> bool {
            false
        }

        pub fn prefill_tokens_qwen35_dense(
            &mut self,
            _token_embds: &[&[f32]],
            _start_pos: usize,
        ) -> Result<(), String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        pub fn step_batch_decode_qwen35(
            _slots: &mut [&mut Self],
            _token_embds: &[&[f32]],
            _positions: &[usize],
            _want_logits: &[bool],
        ) -> Result<Vec<crate::metal_qwen4_resident_types::Qwen35BatchDecodeOutput>, String>
        {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        pub fn prefill_batch_qwen35_dense(
            _slots: &mut [&mut Self],
            _token_embds: &[&[&[f32]]],
            _start_positions: &[usize],
        ) -> Result<(), String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }
    }
}

#[cfg(test)]
#[path = "metal_qwen35_tests.rs"]
mod tests;
