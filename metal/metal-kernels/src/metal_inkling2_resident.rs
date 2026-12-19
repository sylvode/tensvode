//! Single-`MTLCommandBuffer` full GPU-resident Apple Silicon Metal executor for
//! `inkling2_loop` (`Inkling 2 Mini` / `TML-d24-varloop`) models.

#![allow(dead_code)]

pub use crate::metal_inkling2_resident_types::{
    Ink2MoeQuantKind, Ink2SlotRouterTrace, Inkling2HeaderUpload, Inkling2LayerUpload,
    Inkling2LoopLayerUpload, Inkling2ModelUpload, Inkling2ResidentConfig, MAX_INK2_RES_BLOCKS,
};
use crate::metal_inkling2_resident_types::{validate_header, validate_upload};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::time::Instant;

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
    };
    use crate::metal_inkling2_prefill_msl::MAX_INK2_PREFILL_BATCH;
    use crate::metal_inkling2_resident_msl::MSL_INKLING2_RESIDENT_SOURCE;
    pub(crate) use crate::metal_inkling2_resident_types::{
        GpuInk2Layer, GpuInk2LoopLayer, GpuInk2SlotState, MtlBuf,
    };
    use crate::metal_inkling2_resident_types::{
        Ink2AddScaledParams, Ink2CopyParams, Ink2EmbdParams, Ink2GemvParams, Ink2LmHeadParams,
        Ink2LoopApplyParams, Ink2LoopPairBatchParams, Ink2MixDepthNormParams, Ink2MixDepthParams,
        Ink2RmsNormParams, f32_to_f16_bits,
    };
    use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

    use super::{
        Ink2SlotRouterTrace, Inkling2HeaderUpload, Inkling2LayerUpload, Inkling2ModelUpload,
        Inkling2ResidentConfig, MAX_INK2_RES_BLOCKS, flash_decode, prefill, validate_header,
        validate_upload, verify,
    };

    pub(super) type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    pub(super) struct Ink2Pipelines {
        pub(super) embd_q8_norm: MtlPso,
        pub(super) copy_f32: MtlPso,
        pub(super) add_scaled_f32: MtlPso,
        pub(super) rmsnorm: MtlPso,
        pub(super) mix_depth: MtlPso,
        pub(super) mix_depth_rmsnorm: MtlPso,
        pub(super) rmsnorm_pair_batch: MtlPso,
        pub(super) loop_ctrl_apply_f16: MtlPso,
        pub(super) gemv_q8_0: MtlPso,
        pub(super) wo_q8_postconv_res: MtlPso,
        pub(super) gemv_f16: MtlPso,
        pub(super) shortconv_k_clip_store: MtlPso,
        pub(super) shortconv_v_norm_store: MtlPso,
        pub(super) q_r_clip_tau: MtlPso,
        pub(super) gqa_rel_sink_gate: MtlPso,
        pub(super) router_select_topk: MtlPso,
        pub(super) moe_gate_up_nvfp4: MtlPso,
        pub(super) moe_gate_up_q5_k: MtlPso,
        pub(super) moe_down_post_nvfp4: MtlPso,
        pub(super) moe_down_post_q8_0: MtlPso,
        pub(super) lmhead_q8_argmax1: MtlPso,
        pub(super) lmhead_q8_logits: MtlPso,
        pub(super) argmax_stage2: MtlPso,
    }

    pub(super) struct GpuInk2Scratch {
        pub(super) cur: MtlBuf,
        pub(super) inp_sa: MtlBuf,
        pub(super) ffn_inp: MtlBuf,
        pub(super) prelude: MtlBuf,
        pub(super) bank_out: MtlBuf,
        pub(super) blocks_norm: MtlBuf,
        pub(super) prelude_blocks: MtlBuf,
        pub(super) bank_norm: MtlBuf,
        pub(super) attn_in: MtlBuf,     // [3 * n_embd]
        pub(super) attn_normed: MtlBuf, // [3 * n_embd]
        pub(super) loop_msgs: MtlBuf,   // [4 * n_embd]
        pub(super) ctrl_pair: MtlBuf,   // [3 * 2 * n_embd] for 3 concurrent Q/K/V branches
        pub(super) ctrl_h: MtlBuf,      // [3 * rank] for 3 concurrent Q/K/V branches
        pub(super) q_buf: MtlBuf,
        pub(super) k_raw: MtlBuf,
        pub(super) v_raw: MtlBuf,
        pub(super) k_dyn: MtlBuf,
        pub(super) v_dyn: MtlBuf,
        pub(super) r_buf: MtlBuf,
        pub(super) sinks: MtlBuf,
        pub(super) gate_logits: MtlBuf,
        pub(super) attn_out: MtlBuf,
        pub(super) ffn_in: MtlBuf,
        pub(super) ffn_normed: MtlBuf,
        pub(super) router_logits: MtlBuf, // [n_expert]
        pub(super) exp_ids: MtlBuf,
        pub(super) exp_weights: MtlBuf,
        pub(super) router_trace_ids: MtlBuf,
        pub(super) router_trace_weights: MtlBuf,
        pub(super) moe_hidden: MtlBuf,
        pub(super) dummy_f32: MtlBuf,
        pub(super) partial_vals: MtlBuf,
        pub(super) partial_idx: MtlBuf,
        pub(super) out_token: MtlBuf,
        pub(super) pass1_wb_delta: MtlBuf,
    }

    fn upload_f32_as_f16(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[f32],
    ) -> Result<MtlBuf, String> {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        create_shared_u8_buffer(device, &bytes).map_err(|e| format!("{e:?}"))
    }

    pub(super) fn memory_barrier(encoder: &AnyObject) {
        // SAFETY: `encoder` is an active concurrent MTLComputeCommandEncoder; scope 1 = Buffers.
        unsafe {
            let _: () = msg_send![encoder, memoryBarrierWithScope: 1_usize];
        }
    }

    fn zero_buffer(buf: &MtlBuf) {
        let len = buf.length();
        // SAFETY: `StorageModeShared` buffer contents are CPU-writable for `len` bytes.
        unsafe {
            let ptr = buf.contents().as_ptr().cast::<u8>();
            core::ptr::write_bytes(ptr, 0, len);
        }
    }

    pub(super) fn fill_u32_buffer(buf: &MtlBuf, val: u32) {
        let count = buf.length() / 4;
        // SAFETY: `StorageModeShared` buffer is 4-byte aligned and writable for `count` u32s.
        unsafe {
            let ptr = buf.contents().as_ptr().cast::<u32>();
            for i in 0..count {
                *ptr.add(i) = val;
            }
        }
    }

    fn read_u32_first(buf: &MtlBuf) -> u32 {
        // SAFETY: `buf` is a shared GPU buffer of at least 4 bytes written prior to completion.
        unsafe { *buf.contents().as_ptr().cast::<u32>() }
    }

    fn upload_f32(device: &ProtocolObject<dyn MTLDevice>, data: &[f32]) -> Result<MtlBuf, String> {
        create_shared_f32_buffer(device, data).map_err(|e| format!("{e:?}"))
    }

    fn upload_u8(device: &ProtocolObject<dyn MTLDevice>, data: &[u8]) -> Result<MtlBuf, String> {
        create_shared_u8_buffer(device, data).map_err(|e| format!("{e:?}"))
    }

    pub(super) fn alloc_f32(
        device: &ProtocolObject<dyn MTLDevice>,
        count: usize,
    ) -> Result<MtlBuf, String> {
        let buf = alloc_shared_buffer(device, count.max(1) * core::mem::size_of::<f32>())
            .map_err(|e| format!("{e:?}"))?;
        zero_buffer(&buf);
        Ok(buf)
    }

    pub(super) fn alloc_bytes(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
    ) -> Result<MtlBuf, String> {
        let buf = alloc_shared_buffer(device, bytes.max(4)).map_err(|e| format!("{e:?}"))?;
        zero_buffer(&buf);
        Ok(buf)
    }

    /// Single-`MTLCommandBuffer` GPU-resident `inkling2_loop` Metal session.
    pub struct MetalResidentInkling2Session {
        pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(super) cfg: Inkling2ResidentConfig,
        pub(super) psos: Ink2Pipelines,
        pub(super) v_psos: verify::Ink2VerifyPipelines,
        pub(super) token_embd: MtlBuf,
        pub(super) token_embd_norm: MtlBuf,
        pub(super) output_weight: MtlBuf,
        pub(super) output_norm: MtlBuf,
        pub(super) output_res_query: MtlBuf,
        pub(super) layers: Vec<GpuInk2Layer>,
        pub(super) orig_exp_probs_b: Vec<Option<Vec<f32>>>,
        pub(super) loop_layers: Vec<GpuInk2LoopLayer>,
        pub(super) slots: Vec<GpuInk2SlotState>,
        pub(super) scratch: GpuInk2Scratch,
        pub(super) v_scratch: verify::Ink2VerifyScratch,
        pub(super) p_state: Option<prefill::Ink2PrefillState>,
        pub(super) splitkv: flash_decode::Ink2SplitKvState,
        pub(super) logits_out: Option<MtlBuf>,
        pub(super) seq_pos: usize,
        pub(super) lm_stage1_groups: usize,
        pub(super) profile: u8,
        pub(super) profile_steps: usize,
        pub(super) last_verify_gpu_ms: f64,
        pub(super) pass1_wb_gate: f32,
    }

    // SAFETY: Metal objects are thread-safe; mutable step methods require `&mut self`.
    unsafe impl Send for MetalResidentInkling2Session {}

    impl MetalResidentInkling2Session {
        /// Uploads all 24 physical layer weights and allocates 48-slot GPU KV/conv state.
        pub fn new(upload: Inkling2ModelUpload) -> Result<Self, String> {
            validate_upload(&upload)?;
            let mut layer_iter = upload.layers.into_iter();
            let header = Inkling2HeaderUpload {
                config: upload.config,
                token_embd_q8: upload.token_embd_q8,
                token_embd_norm: upload.token_embd_norm,
                output_weight_q8: upload.output_weight_q8,
                output_norm: upload.output_norm,
                output_res_query: upload.output_res_query,
                loop_layers: upload.loop_layers,
            };
            Self::new_streaming(header, |_| {
                layer_iter
                    .next()
                    .ok_or_else(|| "missing Inkling2 layer in upload".to_string())
            })
        }

        /// Streaming layer-by-layer upload: drops each layer's host buffers immediately after
        /// Metal upload so 32 GB Macs avoid 2x host+GPU peak memory footprint during loading.
        pub fn new_streaming<F>(
            header: Inkling2HeaderUpload,
            mut load_layer: F,
        ) -> Result<Self, String>
        where
            F: FnMut(usize) -> Result<Inkling2LayerUpload, String>,
        {
            validate_header(&header.config, header.loop_layers.len())?;
            let cfg = header.config;
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let lib = compile_library(&device, MSL_INKLING2_RESIDENT_SOURCE)
                .map_err(|e| format!("Inkling2 MSL compile failed: {e:?}"))?;

            let pso = |name: &str| {
                pipeline_from_library(&device, &lib, name)
                    .map_err(|e| format!("PSO `{name}` failed: {e:?}"))
            };
            let psos = Ink2Pipelines {
                embd_q8_norm: pso("tv_ink2_embd_q8_0_norm")?,
                copy_f32: pso("tv_ink2_copy_f32")?,
                add_scaled_f32: pso("tv_ink2_add_scaled_f32")?,
                rmsnorm: pso("tv_ink2_rmsnorm")?,
                mix_depth: pso("tv_ink2_mix_depth")?,
                mix_depth_rmsnorm: pso("tv_ink2_mix_depth_rmsnorm")?,
                rmsnorm_pair_batch: pso("tv_ink2_rmsnorm_pair_batch")?,
                loop_ctrl_apply_f16: pso("tv_ink2_loop_ctrl_apply_f16")?,
                gemv_q8_0: pso("tv_ink2_gemv_q8_0")?,
                wo_q8_postconv_res: pso("tv_ink2_wo_q8_postconv_res")?,
                gemv_f16: pso("tv_ink2_gemv_f16")?,
                shortconv_k_clip_store: pso("tv_ink2_shortconv_k_clip_store")?,
                shortconv_v_norm_store: pso("tv_ink2_shortconv_v_norm_store")?,
                q_r_clip_tau: pso("tv_ink2_q_r_clip_tau")?,
                gqa_rel_sink_gate: pso("tv_ink2_gqa_rel_sink_gate")?,
                router_select_topk: pso("tv_ink2_router_select_topk")?,
                moe_gate_up_nvfp4: pso("tv_ink2_moe_gate_up_situ_nvfp4")?,
                moe_gate_up_q5_k: pso("tv_ink2_moe_gate_up_situ_q5_k")?,
                moe_down_post_nvfp4: pso("tv_ink2_moe_down_postconv_res_nvfp4")?,
                moe_down_post_q8_0: pso("tv_ink2_moe_down_postconv_res_q8_0")?,
                lmhead_q8_argmax1: pso("tv_ink2_lmhead_q8_0_softcap_argmax1")?,
                lmhead_q8_logits: pso("tv_ink2_lmhead_q8_0_softcap_logits")?,
                argmax_stage2: pso("tv_ink2_argmax_stage2")?,
            };

            let token_embd = upload_u8(&device, &header.token_embd_q8)?;
            let token_embd_norm = upload_f32(&device, &header.token_embd_norm)?;
            let output_weight = upload_u8(&device, &header.output_weight_q8)?;
            let output_norm = upload_f32(&device, &header.output_norm)?;
            let output_res_query = upload_f32(&device, &header.output_res_query)?;
            let loop_uploads = header.loop_layers;
            drop(header.token_embd_q8);
            drop(header.output_weight_q8);

            let mut layers = Vec::with_capacity(cfg.block_count);
            let mut orig_exp_probs_b = Vec::with_capacity(cfg.block_count);
            for i in 0..cfg.block_count {
                let l = load_layer(i)?;
                orig_exp_probs_b.push(l.exp_probs_b.clone());
                let attn_qkv_inp_norm = if l.is_swa {
                    None
                } else {
                    let mut cat = Vec::with_capacity(3 * cfg.n_embd);
                    for opt in [&l.attn_q_inp_norm, &l.attn_k_inp_norm, &l.attn_v_inp_norm] {
                        if let Some(v) = opt {
                            cat.extend_from_slice(v);
                        } else {
                            cat.resize(cat.len() + cfg.n_embd, 1.0_f32);
                        }
                    }
                    Some(upload_f32(&device, &cat)?)
                };
                layers.push(GpuInk2Layer {
                    is_swa: l.is_swa,
                    attn_res_query: match l.attn_res_query {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_norm_swa: match l.attn_norm_swa {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_qkv_inp_norm,
                    attn_k_conv_proj_f16: match l.attn_k_conv_proj {
                        Some(v) => Some(upload_f32_as_f16(&device, &v)?),
                        None => None,
                    },
                    attn_v_conv_proj_f16: match l.attn_v_conv_proj {
                        Some(v) => Some(upload_f32_as_f16(&device, &v)?),
                        None => None,
                    },
                    wq: upload_u8(&device, &l.wq_q8)?,
                    wk: upload_u8(&device, &l.wk_q8)?,
                    wv: upload_u8(&device, &l.wv_q8)?,
                    wo: upload_u8(&device, &l.wo_q8)?,
                    wqkv_gate: upload_u8(&device, &l.wqkv_gate_q8)?,
                    attn_rel: upload_u8(&device, &l.attn_rel_q8)?,
                    attn_sink_proj_f16: upload_f32_as_f16(&device, &l.attn_sink_proj)?,
                    attn_q_clip: upload_f32(&device, &l.attn_q_clip)?,
                    attn_rel_clip: upload_f32(&device, &l.attn_rel_clip)?,
                    attn_rel_bias: upload_f32(&device, &l.attn_rel_bias)?,
                    attn_k_conv: upload_f32(&device, &l.attn_k_conv)?,
                    attn_v_conv: upload_f32(&device, &l.attn_v_conv)?,
                    attn_post_conv: upload_f32(&device, &l.attn_post_conv)?,
                    ffn_res_query: upload_f32(&device, &l.ffn_res_query)?,
                    ffn_norm: upload_f32(&device, &l.ffn_norm)?,
                    ffn_gate_inp_f16: upload_f32_as_f16(&device, &l.ffn_gate_inp)?,
                    exp_probs_b: match l.exp_probs_b {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    ffn_gate_up_kind: l.ffn_gate_up_kind,
                    ffn_gate_up: upload_u8(&device, &l.ffn_gate_up_bytes)?,
                    ffn_gate_up_scales: upload_f32(&device, &l.ffn_gate_up_scales)?,
                    ffn_down_kind: l.ffn_down_kind,
                    ffn_down: upload_u8(&device, &l.ffn_down_bytes)?,
                    ffn_down_scales: upload_f32(&device, &l.ffn_down_scales)?,
                    ffn_post_conv: upload_f32(&device, &l.ffn_post_conv)?,
                });
            }

            let mut loop_layers = Vec::with_capacity(loop_uploads.len());
            for ll in loop_uploads {
                let mut cd = Vec::with_capacity(4);
                let mut cg = Vec::with_capacity(4);
                let mut cf = Vec::with_capacity(4);
                for c in 0..4 {
                    cd.push(upload_f32_as_f16(&device, &ll.ctrl_down[c])?);
                    cg.push(upload_f32_as_f16(&device, &ll.ctrl_gain[c])?);
                    cf.push(upload_f32_as_f16(&device, &ll.ctrl_forget[c])?);
                }
                let ctrl_down_f16: [MtlBuf; 4] = cd
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_down buffers".to_string())?;
                let ctrl_gain_f16: [MtlBuf; 4] = cg
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_gain buffers".to_string())?;
                let ctrl_forget_f16: [MtlBuf; 4] = cf
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_forget buffers".to_string())?;
                loop_layers.push(GpuInk2LoopLayer {
                    msg_query: upload_f32(&device, &ll.msg_query)?,
                    ctrl_down_f16,
                    ctrl_gain_f16,
                    ctrl_forget_f16,
                });
            }

            let n_slots = cfg.effective_layer_count();
            let core_len = cfg.loop_end - cfg.loop_start;
            let kv_dim = cfg.n_head_kv * cfg.head_dim;
            let hlen = cfg.shortconv_l_cache.saturating_sub(1);
            let hist_stride = hlen + MAX_INK2_VERIFY_BATCH;
            let mut slots = Vec::with_capacity(n_slots);
            for slot in 0..n_slots {
                let ip = if slot < cfg.block_count {
                    slot
                } else {
                    cfg.loop_start + (slot - cfg.block_count) % core_len
                };
                let is_swa = layers[ip].is_swa;
                let cap = if is_swa {
                    cfg.sliding_window + MAX_INK2_PREFILL_BATCH
                } else {
                    cfg.max_seq_len
                        .clamp(64, prefill::INK2_INITIAL_GLOBAL_KV_CAP)
                };
                let kv_bytes = cap * kv_dim * 2;
                let pos_cache = alloc_bytes(&device, cap * 4)?;
                fill_u32_buffer(&pos_cache, u32::MAX);
                slots.push(GpuInk2SlotState {
                    is_swa,
                    capacity: cap,
                    k_cache: alloc_bytes(&device, kv_bytes)?,
                    v_cache: alloc_bytes(&device, kv_bytes)?,
                    pos_cache,
                    k_conv_hist: alloc_f32(&device, kv_dim * hist_stride)?,
                    v_conv_hist: alloc_f32(&device, kv_dim * hist_stride)?,
                    attn_post_hist: alloc_f32(&device, cfg.n_embd * hist_stride)?,
                    ffn_post_hist: alloc_f32(&device, cfg.n_embd * hist_stride)?,
                });
            }

            let (v_psos, v_scratch) = verify::init_verify_state(&device, &cfg)?;

            let lm_stage1_groups = cfg.vocab_size_unpadded.div_ceil(16);
            let q_dim = cfg.n_head * cfg.head_dim;
            let scratch = GpuInk2Scratch {
                cur: alloc_f32(&device, cfg.n_embd)?,
                inp_sa: alloc_f32(&device, cfg.n_embd)?,
                ffn_inp: alloc_f32(&device, cfg.n_embd)?,
                prelude: alloc_f32(&device, cfg.n_embd)?,
                bank_out: alloc_f32(&device, cfg.n_embd)?,
                blocks_norm: alloc_f32(&device, MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
                prelude_blocks: alloc_f32(&device, MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
                bank_norm: alloc_f32(&device, MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
                attn_in: alloc_f32(&device, 3 * cfg.n_embd)?,
                attn_normed: alloc_f32(&device, 3 * cfg.n_embd)?,
                loop_msgs: alloc_f32(&device, 4 * cfg.n_embd)?,
                ctrl_pair: alloc_f32(&device, 3 * 2 * cfg.n_embd)?,
                ctrl_h: alloc_f32(&device, 3 * cfg.loop_gate_rank)?,
                q_buf: alloc_f32(&device, q_dim)?,
                k_raw: alloc_f32(&device, kv_dim)?,
                v_raw: alloc_f32(&device, kv_dim)?,
                k_dyn: alloc_f32(&device, cfg.shortconv_l_cache * cfg.n_head_kv)?,
                v_dyn: alloc_f32(&device, cfg.shortconv_l_cache * cfg.n_head_kv)?,
                r_buf: alloc_f32(&device, cfg.n_head * cfg.d_rel)?,
                sinks: alloc_f32(&device, cfg.n_head)?,
                gate_logits: alloc_f32(&device, q_dim)?,
                attn_out: alloc_f32(&device, q_dim)?,
                ffn_in: alloc_f32(&device, cfg.n_embd)?,
                ffn_normed: alloc_f32(&device, cfg.n_embd)?,
                router_logits: alloc_f32(&device, cfg.n_expert)?,
                exp_ids: alloc_bytes(&device, cfg.n_expert_used * 4)?,
                exp_weights: alloc_f32(&device, cfg.n_expert_used)?,
                router_trace_ids: alloc_bytes(&device, n_slots * cfg.n_expert_used * 4)?,
                router_trace_weights: alloc_f32(&device, n_slots * cfg.n_expert_used)?,
                moe_hidden: alloc_f32(&device, cfg.n_expert_used * cfg.n_ff_exp)?,
                dummy_f32: alloc_f32(&device, 4)?,
                partial_vals: alloc_f32(&device, lm_stage1_groups)?,
                partial_idx: alloc_bytes(&device, lm_stage1_groups * 4)?,
                out_token: alloc_bytes(&device, 4)?,
                pass1_wb_delta: alloc_f32(&device, cfg.n_embd)?,
            };

            let splitkv = flash_decode::init_splitkv_state(&device, &cfg)?;
            let profile: u8 = std::env::var("TV_INKLING2_PROFILE")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(0);

            Ok(Self {
                device,
                queue,
                cfg,
                psos,
                v_psos,
                token_embd,
                token_embd_norm,
                output_weight,
                output_norm,
                output_res_query,
                layers,
                orig_exp_probs_b,
                loop_layers,
                slots,
                scratch,
                v_scratch,
                p_state: None,
                splitkv,
                logits_out: None,
                seq_pos: 0,
                lm_stage1_groups,
                profile,
                profile_steps: 0,
                last_verify_gpu_ms: 0.0,
                pass1_wb_gate: 0.0,
            })
        }

        /// Configures Stage 2b in-loop gated residual writeback (`pass=1 -> pass=2`) applied
        /// strictly once on Metal unified memory (`gate_scalar == 0.0` is bit-exact no-op).
        pub fn set_pass1_to_pass2_writeback(
            &mut self,
            gate_scalar: f32,
            delta: &[f32],
        ) -> Result<(), String> {
            if !gate_scalar.is_finite() {
                return Err("Metal Inkling2 writeback gate_scalar must be finite".to_string());
            }
            if gate_scalar == 0.0 {
                self.pass1_wb_gate = 0.0;
                return Ok(());
            }
            if delta.len() != self.cfg.n_embd || !delta.iter().all(|v| v.is_finite()) {
                return Err(
                    "Metal Inkling2 writeback delta must have finite length == n_embd".to_string(),
                );
            }
            // SAFETY: `self.scratch.pass1_wb_delta` is StorageModeShared with `n_embd` f32s.
            unsafe {
                let dst = self
                    .scratch
                    .pass1_wb_delta
                    .contents()
                    .as_ptr()
                    .cast::<f32>();
                core::ptr::copy_nonoverlapping(delta.as_ptr(), dst, self.cfg.n_embd);
            }
            self.pass1_wb_gate = gate_scalar;
            Ok(())
        }

        /// Resets all 48 KV and causal short-convolution states to position 0.
        pub fn reset_state(&mut self) {
            for s in &self.slots {
                fill_u32_buffer(&s.pos_cache, u32::MAX);
                zero_buffer(&s.k_conv_hist);
                zero_buffer(&s.v_conv_hist);
                zero_buffer(&s.attn_post_hist);
                zero_buffer(&s.ffn_post_hist);
            }
            self.seq_pos = 0;
        }

        /// Returns the exact hardware GPU time (ms) of the most recent `verify_tokens_batch` call.
        #[must_use]
        pub fn last_verify_gpu_ms(&self) -> f64 {
            self.last_verify_gpu_ms
        }

        /// Returns the current sequence position cached in the session.
        #[must_use]
        pub fn seq_pos(&self) -> usize {
            self.seq_pos
        }

        /// Prefills a batch of prompt tokens using tiled GPU chunks (`B=128` default).
        pub fn prefill_tokens_batch(&mut self, token_ids: &[u32]) -> Result<(), String> {
            let tile = self.prefill_tile_size();
            for chunk in token_ids.chunks(tile) {
                self.prefill_tile(chunk, false)?;
            }
            Ok(())
        }

        pub(crate) fn shared_device_mtl(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
            &self.device
        }

        /// Applies a logical per-layer expert keep mask by setting pruned experts' router
        /// selection bias (`exp_probs_b`) to `-1e9` (idempotent against original biases).
        pub fn apply_expert_keep_mask(
            &mut self,
            layer_keep_masks: &std::collections::BTreeMap<usize, Vec<usize>>,
        ) -> Result<(), String> {
            let n_exp = self.cfg.n_expert;
            let top_k = self.cfg.n_expert_used;
            for (&ip, keep) in layer_keep_masks {
                if ip >= self.layers.len() {
                    return Err(format!("expert mask layer {ip} exceeds block_count"));
                }
                if keep.len() < top_k {
                    return Err(format!(
                        "layer {ip} surviving experts {} < top_k {}",
                        keep.len(),
                        top_k
                    ));
                }
                let mut allowed = vec![false; n_exp];
                for &eid in keep {
                    if eid >= n_exp {
                        return Err(format!("expert mask id {eid} >= n_expert {n_exp}"));
                    }
                    allowed[eid] = true;
                }
                let mut masked = self.orig_exp_probs_b[ip]
                    .clone()
                    .unwrap_or_else(|| vec![0.0_f32; n_exp]);
                for (e, slot) in masked.iter_mut().enumerate() {
                    if !allowed[e] {
                        *slot = -1.0e9_f32;
                    }
                }
                self.layers[ip].exp_probs_b = Some(upload_f32(&self.device, &masked)?);
            }
            self.reset_state();
            Ok(())
        }

        /// Executes one token forward pass (skipping LM head) and captures observed top-K expert
        /// IDs and routing weights across all effective slots (including all `loop_count` passes
        /// of `loop_start..loop_end`).
        pub fn step_token_router_trace(
            &mut self,
            token_id: u32,
        ) -> Result<Vec<Ink2SlotRouterTrace>, String> {
            if self.seq_pos >= self.cfg.max_seq_len {
                return Err("Inkling2 session exceeded max_seq_len".to_string());
            }
            self.ensure_global_kv_capacity(self.seq_pos + 1)?;
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;
            self.encode_full_step_with_trace(&encoder, token_id, self.seq_pos, false, None, true);
            self.seq_pos += 1;
            // SAFETY: `encoder` is active.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

            let n_slots = self.cfg.effective_layer_count();
            let top_k = self.cfg.n_expert_used;
            let total = n_slots * top_k;
            let mut ids_flat = vec![0_u32; total];
            let mut wts_flat = vec![0.0_f32; total];
            // SAFETY: `StorageModeShared` buffers finished GPU write and hold `total` elements.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.scratch
                        .router_trace_ids
                        .contents()
                        .as_ptr()
                        .cast::<u32>(),
                    ids_flat.as_mut_ptr(),
                    total,
                );
                core::ptr::copy_nonoverlapping(
                    self.scratch
                        .router_trace_weights
                        .contents()
                        .as_ptr()
                        .cast::<f32>(),
                    wts_flat.as_mut_ptr(),
                    total,
                );
            }
            let n_phys = self.cfg.block_count;
            let start = self.cfg.loop_start;
            let core_len = self.cfg.loop_end - start;
            let mut traces = Vec::with_capacity(n_slots);
            for slot in 0..n_slots {
                let (physical_layer, pass) = if slot < n_phys {
                    (slot, 0)
                } else {
                    let rem = slot - n_phys;
                    (start + rem % core_len, 1 + rem / core_len)
                };
                let base = slot * top_k;
                traces.push(Ink2SlotRouterTrace {
                    slot,
                    physical_layer,
                    pass,
                    expert_ids: ids_flat[base..base + top_k].to_vec(),
                    expert_weights: wts_flat[base..base + top_k].to_vec(),
                });
            }
            Ok(traces)
        }

        /// Executes one token forward pass through all 48 effective layers + 200K LM head
        /// + GPU Argmax in a single concurrent `MTLCommandBuffer`.
        pub fn step_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
            if self.seq_pos >= self.cfg.max_seq_len {
                return Err("Inkling2 session exceeded max_seq_len".to_string());
            }
            self.ensure_global_kv_capacity(self.seq_pos + 1)?;
            let t0 = if self.profile > 0 {
                Some(Instant::now())
            } else {
                None
            };
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            self.encode_full_step(&encoder, token_id, self.seq_pos, true, None);
            self.seq_pos += 1;

            // SAFETY: `encoder` is active.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            let t_enc = t0.map(|s| s.elapsed().as_secs_f64() * 1000.0);
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            if let (Some(t_start), Some(enc_ms)) = (t0, t_enc) {
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                // SAFETY: `cmd_buf` has completed; GPU timestamps are valid doubles in seconds.
                let (gpu_s, gpu_e): (f64, f64) = unsafe {
                    (
                        msg_send![&*cmd_buf, GPUStartTime],
                        msg_send![&*cmd_buf, GPUEndTime],
                    )
                };
                let gpu_ms = (gpu_e - gpu_s) * 1000.0;
                self.profile_steps += 1;
                if self.profile_steps <= 4 || self.profile_steps % 16 == 0 {
                    eprintln!(
                        "[ink2-prof] step={} pos={} total={total_ms:.2}ms enc={enc_ms:.2}ms gpu_hw={gpu_ms:.2}ms ({:.1} tok/s)",
                        self.profile_steps,
                        self.seq_pos,
                        1000.0 / total_ms.max(1e-6)
                    );
                }
            }
            Ok(read_u32_first(&self.scratch.out_token))
        }

        pub(super) fn encode_copy(
            &self,
            encoder: &AnyObject,
            src: &MtlBuf,
            src_off: usize,
            dst: &MtlBuf,
            dst_off: usize,
            count: usize,
        ) {
            if count == 0 {
                return;
            }
            let p = Ink2CopyParams {
                src_off: src_off as u32,
                dst_off: dst_off as u32,
                count: count as u32,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: count.div_ceil(256),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.copy_f32];
                let _: () =
                    msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2CopyParams>(),
                    atIndex: 2_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_rmsnorm(
            &self,
            encoder: &AnyObject,
            src: &MtlBuf,
            src_byte_off: usize,
            gamma: Option<(&MtlBuf, usize)>,
            dst: &MtlBuf,
            dst_float_off: usize,
            eps: f32,
        ) {
            let p = Ink2RmsNormParams {
                n_embd: self.cfg.n_embd as u32,
                dst_off: dst_float_off as u32,
                eps,
                has_gamma: u32::from(gamma.is_some()),
            };
            let (g_buf, g_off) = gamma.unwrap_or((&self.scratch.dummy_f32, 0));
            let tg = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.rmsnorm];
                let _: () =
                    msg_send![encoder, setBuffer: &**src, offset: src_byte_off, atIndex: 0_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**g_buf, offset: g_off, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2RmsNormParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_mix_depth(
            &self,
            encoder: &AnyObject,
            blocks_norm: &MtlBuf,
            n_blocks: usize,
            cur: &MtlBuf,
            query: &MtlBuf,
            n_queries: usize,
            out: &MtlBuf,
        ) {
            let p = Ink2MixDepthParams {
                n_embd: self.cfg.n_embd as u32,
                n_blocks: n_blocks as u32,
                n_queries: n_queries as u32,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: n_queries,
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.mix_depth];
                let _: () = msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MixDepthParams>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_mix_depth_rmsnorm(
            &self,
            encoder: &AnyObject,
            blocks_norm: &MtlBuf,
            n_blocks: usize,
            cur: &MtlBuf,
            query: &MtlBuf,
            gamma: &MtlBuf,
            n_queries: usize,
            gamma_stride: usize,
            eps: f32,
            out: &MtlBuf,
        ) {
            let p = Ink2MixDepthNormParams {
                n_embd: self.cfg.n_embd as u32,
                n_blocks: n_blocks as u32,
                n_queries: n_queries as u32,
                gamma_stride: gamma_stride as u32,
                eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let tg = MtlSize {
                width: n_queries,
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.mix_depth_rmsnorm];
                let _: () = msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**gamma, offset: 0_usize, atIndex: 3_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MixDepthNormParams>(),
                    atIndex: 5_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_gemv_q8(
            &self,
            encoder: &AnyObject,
            x: &MtlBuf,
            x_byte_off: usize,
            w: &MtlBuf,
            out: &MtlBuf,
            in_dim: usize,
            out_dim: usize,
        ) {
            let p = Ink2GemvParams {
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                blocks: in_dim.div_ceil(32) as u32,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: out_dim.div_ceil(8),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.gemv_q8_0];
                let _: () =
                    msg_send![encoder, setBuffer: &**x, offset: x_byte_off, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2GemvParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_gemv_f16(
            &self,
            encoder: &AnyObject,
            x: &MtlBuf,
            x_byte_off: usize,
            w_f16: &MtlBuf,
            out: &MtlBuf,
            out_byte_off: usize,
            in_dim: usize,
            out_dim: usize,
        ) {
            let p = Ink2GemvParams {
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                blocks: 0,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.gemv_f16];
                let _: () =
                    msg_send![encoder, setBuffer: &**x, offset: x_byte_off, atIndex: 0_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**w_f16, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: out_byte_off, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2GemvParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        /// Executes `n_branches` (`3` for Q/K/V or `1` for FFN) FP16 loop controllers concurrently.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn encode_loop_control_batch(
            &self,
            encoder: &AnyObject,
            cur_buf: &MtlBuf,
            cur_base: usize,
            msg_base: usize,
            ll: &GpuInk2LoopLayer,
            ctrl_start: usize,
            n_branches: usize,
        ) {
            let n_embd = self.cfg.n_embd;
            let rank = self.cfg.loop_gate_rank;
            let pair_p = Ink2LoopPairBatchParams {
                n_embd: n_embd as u32,
                n_branches: n_branches as u32,
                cur_base: cur_base as u32,
                msg_base: msg_base as u32,
            };
            let tg_pair = MtlSize {
                width: 2,
                height: n_branches,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.rmsnorm_pair_batch];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.loop_msgs,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.ctrl_pair,
                    offset: 0_usize,
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&pair_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2LoopPairBatchParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_pair, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);

            let pair_stride_bytes = 2 * n_embd * core::mem::size_of::<f32>();
            let h_stride_bytes = rank * core::mem::size_of::<f32>();
            for b in 0..n_branches {
                self.encode_gemv_f16(
                    encoder,
                    &self.scratch.ctrl_pair,
                    b * pair_stride_bytes,
                    &ll.ctrl_down_f16[ctrl_start + b],
                    &self.scratch.ctrl_h,
                    b * h_stride_bytes,
                    2 * n_embd,
                    rank,
                );
            }
            memory_barrier(encoder);

            let tg_app = MtlSize {
                width: n_embd.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg_app = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            for b in 0..n_branches {
                let app_p = Ink2LoopApplyParams {
                    n_embd: n_embd as u32,
                    rank: rank as u32,
                    cur_off: (cur_base + b * n_embd) as u32,
                    msg_off: (msg_base + b * n_embd) as u32,
                };
                // SAFETY: active encoder; buffers remain alive through command buffer completion.
                unsafe {
                    let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.loop_ctrl_apply_f16];
                    let _: () = msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![
                        encoder,
                        setBuffer: &*self.scratch.loop_msgs,
                        offset: 0_usize,
                        atIndex: 1_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        setBuffer: &*self.scratch.ctrl_h,
                        offset: b * h_stride_bytes,
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        setBuffer: &*ll.ctrl_gain_f16[ctrl_start + b],
                        offset: 0_usize,
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        setBuffer: &*ll.ctrl_forget_f16[ctrl_start + b],
                        offset: 0_usize,
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&app_p).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2LoopApplyParams>(),
                        atIndex: 5_usize
                    ];
                    let _: () = msg_send![encoder, dispatchThreadgroups: tg_app, threadsPerThreadgroup: tptg_app];
                }
            }
            memory_barrier(encoder);
        }

        pub(super) fn encode_full_step(
            &self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
            compute_argmax: bool,
            logits_dst: Option<&MtlBuf>,
        ) {
            self.encode_full_step_with_trace(
                encoder,
                token_id,
                pos,
                compute_argmax,
                logits_dst,
                false,
            );
        }

        pub(super) fn encode_full_step_with_trace(
            &self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
            compute_argmax: bool,
            logits_dst: Option<&MtlBuf>,
            record_router_trace: bool,
        ) {
            let n_embd = self.cfg.n_embd;
            let start = self.cfg.loop_start;
            let end = self.cfg.loop_end;
            let n_phys = self.cfg.block_count;
            let tau = 1.0_f32
                + self.cfg.log_scale_alpha
                    * (((pos + 1) as f32) / (self.cfg.log_scale_floor as f32))
                        .max(1.0_f32)
                        .ln();

            // 1. Token embedding lookup + token_embd_norm -> scratch.cur.
            let emb_p = Ink2EmbdParams {
                token_id,
                n_embd: n_embd as u32,
                blocks: n_embd.div_ceil(32) as u32,
                eps: self.cfg.rms_norm_eps,
            };
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; all resident buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.embd_q8_norm];
                let _: () = msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.cur, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2EmbdParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);

            let mut n_blocks = 0_usize;
            for ip in 0..start {
                self.encode_layer(
                    encoder,
                    ip,
                    ip,
                    pos,
                    tau,
                    &mut n_blocks,
                    None,
                    0,
                    record_router_trace,
                );
            }

            // Save prelude state & blocks for multi-pass loop core.
            let prelude_blocks_len = n_blocks;
            self.encode_copy(
                encoder,
                &self.scratch.cur,
                0,
                &self.scratch.prelude,
                0,
                n_embd,
            );
            if prelude_blocks_len > 0 {
                self.encode_copy(
                    encoder,
                    &self.scratch.blocks_norm,
                    0,
                    &self.scratch.prelude_blocks,
                    0,
                    prelude_blocks_len * n_embd,
                );
            }
            memory_barrier(encoder);

            for pass in 0..self.cfg.loop_count {
                let mut n_bank = 0_usize;
                if pass > 0 {
                    if pass == 1 && self.pass1_wb_gate != 0.0 {
                        let wp = Ink2AddScaledParams {
                            scale: self.pass1_wb_gate,
                            count: n_embd as u32,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        let tg_wb = MtlSize {
                            width: n_embd.div_ceil(256),
                            height: 1,
                            depth: 1,
                        };
                        // SAFETY: active encoder; `cur` and `pass1_wb_delta` hold `n_embd` f32s.
                        unsafe {
                            let _: () = msg_send![
                                encoder,
                                setComputePipelineState: &*self.psos.add_scaled_f32
                            ];
                            let _: () = msg_send![encoder, setBuffer: &*self.scratch.cur, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.scratch.pass1_wb_delta, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&wp).cast::<c_void>(),
                                length: core::mem::size_of::<Ink2AddScaledParams>(),
                                atIndex: 2_usize
                            ];
                            let _: () = msg_send![encoder, dispatchThreadgroups: tg_wb, threadsPerThreadgroup: tptg256];
                        }
                        memory_barrier(encoder);
                    }
                    let split_at = (prelude_blocks_len + 1).min(n_blocks);
                    n_bank = n_blocks.saturating_sub(split_at);
                    self.encode_copy(
                        encoder,
                        &self.scratch.cur,
                        0,
                        &self.scratch.bank_out,
                        0,
                        n_embd,
                    );
                    if n_bank > 0 {
                        self.encode_copy(
                            encoder,
                            &self.scratch.blocks_norm,
                            split_at * n_embd,
                            &self.scratch.bank_norm,
                            0,
                            n_bank * n_embd,
                        );
                    }
                    memory_barrier(encoder);
                    self.encode_copy(
                        encoder,
                        &self.scratch.prelude,
                        0,
                        &self.scratch.cur,
                        0,
                        n_embd,
                    );
                    if prelude_blocks_len > 0 {
                        self.encode_copy(
                            encoder,
                            &self.scratch.prelude_blocks,
                            0,
                            &self.scratch.blocks_norm,
                            0,
                            prelude_blocks_len * n_embd,
                        );
                    }
                    n_blocks = prelude_blocks_len;
                    memory_barrier(encoder);
                }
                for ip in start..end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        n_phys + (pass - 1) * (end - start) + (ip - start)
                    };
                    let ll = if pass == 0 {
                        None
                    } else {
                        Some(&self.loop_layers[ip - start])
                    };
                    self.encode_layer(
                        encoder,
                        slot,
                        ip,
                        pos,
                        tau,
                        &mut n_blocks,
                        ll,
                        n_bank,
                        record_router_trace,
                    );
                }
            }

            for ip in end..n_phys {
                self.encode_layer(
                    encoder,
                    ip,
                    ip,
                    pos,
                    tau,
                    &mut n_blocks,
                    None,
                    0,
                    record_router_trace,
                );
            }

            if !compute_argmax && logits_dst.is_none() {
                return;
            }

            // Fused output_res_query depth mix + output_norm -> 4-row/SG Q8_0 LM head.
            self.encode_mix_depth_rmsnorm(
                encoder,
                &self.scratch.blocks_norm,
                n_blocks,
                &self.scratch.cur,
                &self.output_res_query,
                &self.output_norm,
                1,
                0,
                self.cfg.rms_norm_eps,
                &self.scratch.ffn_normed,
            );
            memory_barrier(encoder);

            let lm_p = Ink2LmHeadParams {
                in_dim: n_embd as u32,
                vocab_size: self.cfg.vocab_size_unpadded as u32,
                blocks: n_embd.div_ceil(32) as u32,
                softcap: self.cfg.final_logit_softcapping,
            };
            let tg_lm = MtlSize {
                width: self.lm_stage1_groups,
                height: 1,
                depth: 1,
            };
            let tptg_lm = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            if let Some(dst_logits) = logits_dst {
                // SAFETY: active encoder; buffers remain alive past completion.
                unsafe {
                    let _: () =
                        msg_send![encoder, setComputePipelineState: &*self.psos.lmhead_q8_logits];
                    let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*self.output_weight, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![encoder, setBuffer: &**dst_logits, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2LmHeadParams>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![encoder, dispatchThreadgroups: tg_lm, threadsPerThreadgroup: tptg_lm];
                }
                return;
            }
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.lmhead_q8_argmax1];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.output_weight, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.partial_vals, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.partial_idx, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2LmHeadParams>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_lm, threadsPerThreadgroup: tptg_lm];
            }
            memory_barrier(encoder);

            let count_u32 = self.lm_stage1_groups as u32;
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.argmax_stage2];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.partial_vals, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.partial_idx, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.out_token, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&count_u32).cast::<c_void>(),
                    length: core::mem::size_of::<u32>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }
        }

        /// Encodes ONLY prelude (`0..loop_start`), Loop-1 (`pass == 0`, `loop_start..loop_end`),
        /// and output RMSNorm into `self.scratch.ffn_normed`, skipping passes `1..loop_count`,
        /// postlude, and the 200K LM head GEMV (`lm_head_gemv_calls == 0`).
        pub(super) fn encode_loop1_hidden_step(
            &mut self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
        ) {
            let n_embd = self.cfg.n_embd;
            let start = self.cfg.loop_start;
            let end = self.cfg.loop_end;
            let tau = 1.0_f32
                + self.cfg.log_scale_alpha
                    * (((pos + 1) as f32) / (self.cfg.log_scale_floor as f32))
                        .max(1.0_f32)
                        .ln();

            let emb_p = Ink2EmbdParams {
                token_id,
                n_embd: n_embd as u32,
                blocks: n_embd.div_ceil(32) as u32,
                eps: self.cfg.rms_norm_eps,
            };
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; all resident buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.embd_q8_norm];
                let _: () = msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.cur, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2EmbdParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);

            let mut n_blocks = 0_usize;
            for ip in 0..start {
                self.encode_layer(encoder, ip, ip, pos, tau, &mut n_blocks, None, 0, false);
            }
            for ip in start..end {
                self.encode_layer(encoder, ip, ip, pos, tau, &mut n_blocks, None, 0, false);
            }
            self.encode_rmsnorm(
                encoder,
                &self.scratch.cur,
                0,
                Some((&self.output_norm, 0)),
                &self.scratch.ffn_normed,
                0,
                self.cfg.rms_norm_eps,
            );
            memory_barrier(encoder);
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[path = "metal_inkling2_resident_stub.rs"]
mod imp;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub use imp::Inkling2PrefixCheckpoint;
pub use imp::MetalResidentInkling2Session;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use prefill::Inkling2PrefixCheckpoint;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_inkling2_decode_layer.rs"]
mod decode_layer;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_inkling2_flash_decode.rs"]
mod flash_decode;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_inkling2_prefill.rs"]
mod prefill;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
#[path = "metal_inkling2_verify.rs"]
mod verify;

#[cfg(test)]
#[path = "metal_inkling2_resident_tests.rs"]
mod tests;
