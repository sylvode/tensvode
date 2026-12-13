//! Single-`MTLCommandBuffer` full GPU-resident Apple Silicon Metal executor for
//! `inkling2_loop` (`Inkling 2 Mini` / `TML-d24-varloop`) models.

#![allow(dead_code)]

use crate::metal_inkling2_resident_types::validate_upload;
pub use crate::metal_inkling2_resident_types::{
    Ink2MoeQuantKind, Inkling2LayerUpload, Inkling2LoopLayerUpload, Inkling2ModelUpload,
    Inkling2ResidentConfig, MAX_INK2_RES_BLOCKS,
};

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

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
    };
    use crate::metal_inkling2_resident_msl::MSL_INKLING2_RESIDENT_SOURCE;

    use super::{
        Ink2MoeQuantKind, Inkling2ModelUpload, Inkling2ResidentConfig, MAX_INK2_RES_BLOCKS,
        validate_upload,
    };

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2EmbdParams {
        token_id: u32,
        n_embd: u32,
        blocks: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2CopyParams {
        src_off: u32,
        dst_off: u32,
        count: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2RmsNormParams {
        n_embd: u32,
        dst_off: u32,
        eps: f32,
        has_gamma: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2MixDepthParams {
        n_embd: u32,
        n_blocks: u32,
        n_queries: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2LoopApplyParams {
        n_embd: u32,
        rank: u32,
        cur_off: u32,
        msg_off: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2ShortConvKParams {
        kv_dim: u32,
        head_dim: u32,
        n_head_kv: u32,
        n_conv: u32,
        has_dyn: u32,
        kv_slot: u32,
        pos: u32,
        qk_clip: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2ShortConvVParams {
        kv_dim: u32,
        head_dim: u32,
        n_head_kv: u32,
        n_conv: u32,
        has_dyn: u32,
        kv_slot: u32,
        eps: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2QRClipParams {
        n_head: u32,
        head_dim: u32,
        d_rel: u32,
        qk_clip: f32,
        rel_clip: f32,
        tau: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2AttnParams {
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        d_rel: u32,
        rel_extent: u32,
        cache_len: u32,
        pos: u32,
        qk_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2PostConvParams {
        n_embd: u32,
        n_conv: u32,
        add_res: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2RouterParams {
        n_embd: u32,
        n_expert: u32,
        top_k: u32,
        has_bias: u32,
        weight_scale: f32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2MoeGateUpParams {
        in_dim: u32,
        n_ff: u32,
        blocks: u32,
        top_k: u32,
        situ_beta: f32,
        situ_linear_beta: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2MoeDownParams {
        in_dim: u32,
        out_dim: u32,
        blocks: u32,
        top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2LmHeadParams {
        in_dim: u32,
        vocab_size: u32,
        blocks: u32,
        softcap: f32,
    }

    struct Ink2Pipelines {
        embd_q8_norm: MtlPso,
        copy_f32: MtlPso,
        rmsnorm: MtlPso,
        mix_depth: MtlPso,
        rmsnorm_pair: MtlPso,
        loop_ctrl_apply: MtlPso,
        gemv_q8_0: MtlPso,
        gemv_f32: MtlPso,
        shortconv_k_clip_store: MtlPso,
        shortconv_v_norm_store: MtlPso,
        q_r_clip_tau: MtlPso,
        gqa_rel_sink_gate: MtlPso,
        shortconv_post_res: MtlPso,
        router_sigmoid_topk: MtlPso,
        moe_gate_up_nvfp4: MtlPso,
        moe_gate_up_q5_k: MtlPso,
        moe_down_nvfp4: MtlPso,
        moe_down_q8_0: MtlPso,
        lmhead_q8_argmax1: MtlPso,
        argmax_stage2: MtlPso,
    }

    struct GpuInk2Layer {
        is_swa: bool,
        attn_res_query: Option<MtlBuf>,
        attn_norm_swa: Option<MtlBuf>,
        attn_q_inp_norm: Option<MtlBuf>,
        attn_k_inp_norm: Option<MtlBuf>,
        attn_v_inp_norm: Option<MtlBuf>,
        attn_k_conv_proj: Option<MtlBuf>,
        attn_v_conv_proj: Option<MtlBuf>,
        wq: MtlBuf,
        wk: MtlBuf,
        wv: MtlBuf,
        wo: MtlBuf,
        wqkv_gate: MtlBuf,
        attn_rel: MtlBuf,
        attn_sink_proj: MtlBuf,
        attn_q_clip: MtlBuf,
        attn_rel_clip: MtlBuf,
        attn_rel_bias: MtlBuf,
        attn_k_conv: MtlBuf,
        attn_v_conv: MtlBuf,
        attn_post_conv: MtlBuf,
        ffn_res_query: MtlBuf,
        ffn_norm: MtlBuf,
        ffn_gate_inp: MtlBuf,
        exp_probs_b: Option<MtlBuf>,
        ffn_gate_up_kind: Ink2MoeQuantKind,
        ffn_gate_up: MtlBuf,
        ffn_gate_up_scales: MtlBuf,
        ffn_down_kind: Ink2MoeQuantKind,
        ffn_down: MtlBuf,
        ffn_down_scales: MtlBuf,
        ffn_post_conv: MtlBuf,
    }

    struct GpuInk2LoopLayer {
        msg_query: MtlBuf,
        ctrl_down: [MtlBuf; 4],
        ctrl_gain: [MtlBuf; 4],
        ctrl_forget: [MtlBuf; 4],
    }

    struct GpuInk2SlotState {
        is_swa: bool,
        capacity: usize,
        k_cache: MtlBuf,
        v_cache: MtlBuf,
        pos_cache: MtlBuf,
        k_conv_hist: MtlBuf,
        v_conv_hist: MtlBuf,
        attn_post_hist: MtlBuf,
        ffn_post_hist: MtlBuf,
    }

    struct GpuInk2Scratch {
        cur: MtlBuf,
        inp_sa: MtlBuf,
        ffn_inp: MtlBuf,
        prelude: MtlBuf,
        bank_out: MtlBuf,
        blocks_norm: MtlBuf,
        prelude_blocks: MtlBuf,
        bank_norm: MtlBuf,
        attn_in: MtlBuf,     // [3 * n_embd]
        attn_normed: MtlBuf, // [3 * n_embd]
        loop_msgs: MtlBuf,   // [4 * n_embd]
        ctrl_pair: MtlBuf,   // [2 * n_embd]
        ctrl_h: MtlBuf,      // [rank]
        q_buf: MtlBuf,
        k_raw: MtlBuf,
        v_raw: MtlBuf,
        k_dyn: MtlBuf,
        v_dyn: MtlBuf,
        r_buf: MtlBuf,
        sinks: MtlBuf,
        gate_logits: MtlBuf,
        attn_out: MtlBuf,
        wo_out: MtlBuf,
        ffn_in: MtlBuf,
        ffn_normed: MtlBuf,
        exp_ids: MtlBuf,
        exp_weights: MtlBuf,
        moe_hidden: MtlBuf,
        moe_out: MtlBuf,
        dummy_f32: MtlBuf,
        partial_vals: MtlBuf,
        partial_idx: MtlBuf,
        out_token: MtlBuf,
    }

    fn memory_barrier(encoder: &AnyObject) {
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

    fn alloc_f32(device: &ProtocolObject<dyn MTLDevice>, count: usize) -> Result<MtlBuf, String> {
        let buf = alloc_shared_buffer(device, count.max(1) * core::mem::size_of::<f32>())
            .map_err(|e| format!("{e:?}"))?;
        zero_buffer(&buf);
        Ok(buf)
    }

    fn alloc_bytes(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<MtlBuf, String> {
        let buf = alloc_shared_buffer(device, bytes.max(4)).map_err(|e| format!("{e:?}"))?;
        zero_buffer(&buf);
        Ok(buf)
    }

    /// Single-`MTLCommandBuffer` GPU-resident `inkling2_loop` Metal session.
    pub struct MetalResidentInkling2Session {
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        cfg: Inkling2ResidentConfig,
        psos: Ink2Pipelines,
        token_embd: MtlBuf,
        token_embd_norm: MtlBuf,
        output_weight: MtlBuf,
        output_norm: MtlBuf,
        output_res_query: MtlBuf,
        layers: Vec<GpuInk2Layer>,
        loop_layers: Vec<GpuInk2LoopLayer>,
        slots: Vec<GpuInk2SlotState>,
        scratch: GpuInk2Scratch,
        seq_pos: usize,
        lm_stage1_groups: usize,
    }

    // SAFETY: Metal objects are thread-safe; mutable step methods require `&mut self`.
    unsafe impl Send for MetalResidentInkling2Session {}

    impl MetalResidentInkling2Session {
        /// Uploads all 24 physical layer weights and allocates 48-slot GPU KV/conv state.
        pub fn new(upload: Inkling2ModelUpload) -> Result<Self, String> {
            validate_upload(&upload)?;
            let cfg = upload.config;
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
                rmsnorm: pso("tv_ink2_rmsnorm")?,
                mix_depth: pso("tv_ink2_mix_depth")?,
                rmsnorm_pair: pso("tv_ink2_rmsnorm_pair")?,
                loop_ctrl_apply: pso("tv_ink2_loop_ctrl_apply")?,
                gemv_q8_0: pso("tv_ink2_gemv_q8_0")?,
                gemv_f32: pso("tv_ink2_gemv_f32")?,
                shortconv_k_clip_store: pso("tv_ink2_shortconv_k_clip_store")?,
                shortconv_v_norm_store: pso("tv_ink2_shortconv_v_norm_store")?,
                q_r_clip_tau: pso("tv_ink2_q_r_clip_tau")?,
                gqa_rel_sink_gate: pso("tv_ink2_gqa_rel_sink_gate")?,
                shortconv_post_res: pso("tv_ink2_shortconv_post_res")?,
                router_sigmoid_topk: pso("tv_ink2_router_sigmoid_topk")?,
                moe_gate_up_nvfp4: pso("tv_ink2_moe_gate_up_situ_nvfp4")?,
                moe_gate_up_q5_k: pso("tv_ink2_moe_gate_up_situ_q5_k")?,
                moe_down_nvfp4: pso("tv_ink2_moe_down_sum_nvfp4")?,
                moe_down_q8_0: pso("tv_ink2_moe_down_sum_q8_0")?,
                lmhead_q8_argmax1: pso("tv_ink2_lmhead_q8_0_softcap_argmax1")?,
                argmax_stage2: pso("tv_ink2_argmax_stage2")?,
            };

            let token_embd = upload_u8(&device, &upload.token_embd_q8)?;
            let token_embd_norm = upload_f32(&device, &upload.token_embd_norm)?;
            let output_weight = upload_u8(&device, &upload.output_weight_q8)?;
            let output_norm = upload_f32(&device, &upload.output_norm)?;
            let output_res_query = upload_f32(&device, &upload.output_res_query)?;

            let mut layers = Vec::with_capacity(upload.layers.len());
            for l in upload.layers {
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
                    attn_q_inp_norm: match l.attn_q_inp_norm {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_k_inp_norm: match l.attn_k_inp_norm {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_v_inp_norm: match l.attn_v_inp_norm {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_k_conv_proj: match l.attn_k_conv_proj {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    attn_v_conv_proj: match l.attn_v_conv_proj {
                        Some(v) => Some(upload_f32(&device, &v)?),
                        None => None,
                    },
                    wq: upload_u8(&device, &l.wq_q8)?,
                    wk: upload_u8(&device, &l.wk_q8)?,
                    wv: upload_u8(&device, &l.wv_q8)?,
                    wo: upload_u8(&device, &l.wo_q8)?,
                    wqkv_gate: upload_u8(&device, &l.wqkv_gate_q8)?,
                    attn_rel: upload_u8(&device, &l.attn_rel_q8)?,
                    attn_sink_proj: upload_f32(&device, &l.attn_sink_proj)?,
                    attn_q_clip: upload_f32(&device, &l.attn_q_clip)?,
                    attn_rel_clip: upload_f32(&device, &l.attn_rel_clip)?,
                    attn_rel_bias: upload_f32(&device, &l.attn_rel_bias)?,
                    attn_k_conv: upload_f32(&device, &l.attn_k_conv)?,
                    attn_v_conv: upload_f32(&device, &l.attn_v_conv)?,
                    attn_post_conv: upload_f32(&device, &l.attn_post_conv)?,
                    ffn_res_query: upload_f32(&device, &l.ffn_res_query)?,
                    ffn_norm: upload_f32(&device, &l.ffn_norm)?,
                    ffn_gate_inp: upload_f32(&device, &l.ffn_gate_inp)?,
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

            let mut loop_layers = Vec::with_capacity(upload.loop_layers.len());
            for ll in upload.loop_layers {
                let mut cd = Vec::with_capacity(4);
                let mut cg = Vec::with_capacity(4);
                let mut cf = Vec::with_capacity(4);
                for c in 0..4 {
                    cd.push(upload_f32(&device, &ll.ctrl_down[c])?);
                    cg.push(upload_f32(&device, &ll.ctrl_gain[c])?);
                    cf.push(upload_f32(&device, &ll.ctrl_forget[c])?);
                }
                let ctrl_down: [MtlBuf; 4] = cd
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_down buffers".to_string())?;
                let ctrl_gain: [MtlBuf; 4] = cg
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_gain buffers".to_string())?;
                let ctrl_forget: [MtlBuf; 4] = cf
                    .try_into()
                    .map_err(|_| "expected 4 ctrl_forget buffers".to_string())?;
                loop_layers.push(GpuInk2LoopLayer {
                    msg_query: upload_f32(&device, &ll.msg_query)?,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }

            let n_slots = cfg.effective_layer_count();
            let core_len = cfg.loop_end - cfg.loop_start;
            let kv_dim = cfg.n_head_kv * cfg.head_dim;
            let hlen = cfg.shortconv_l_cache.saturating_sub(1);
            let mut slots = Vec::with_capacity(n_slots);
            for slot in 0..n_slots {
                let ip = if slot < cfg.block_count {
                    slot
                } else {
                    cfg.loop_start + (slot - cfg.block_count) % core_len
                };
                let is_swa = layers[ip].is_swa;
                let cap = if is_swa {
                    cfg.sliding_window
                } else {
                    cfg.max_seq_len.max(64)
                };
                let kv_bytes = cap * kv_dim * 2; // FP16 KV cache
                slots.push(GpuInk2SlotState {
                    is_swa,
                    capacity: cap,
                    k_cache: alloc_bytes(&device, kv_bytes)?,
                    v_cache: alloc_bytes(&device, kv_bytes)?,
                    pos_cache: alloc_bytes(&device, cap * 4)?,
                    k_conv_hist: alloc_f32(&device, kv_dim * hlen)?,
                    v_conv_hist: alloc_f32(&device, kv_dim * hlen)?,
                    attn_post_hist: alloc_f32(&device, cfg.n_embd * hlen)?,
                    ffn_post_hist: alloc_f32(&device, cfg.n_embd * hlen)?,
                });
            }

            let lm_stage1_groups = cfg.vocab_size_unpadded.div_ceil(8);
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
                ctrl_pair: alloc_f32(&device, 2 * cfg.n_embd)?,
                ctrl_h: alloc_f32(&device, cfg.loop_gate_rank)?,
                q_buf: alloc_f32(&device, q_dim)?,
                k_raw: alloc_f32(&device, kv_dim)?,
                v_raw: alloc_f32(&device, kv_dim)?,
                k_dyn: alloc_f32(&device, cfg.shortconv_l_cache * cfg.n_head_kv)?,
                v_dyn: alloc_f32(&device, cfg.shortconv_l_cache * cfg.n_head_kv)?,
                r_buf: alloc_f32(&device, cfg.n_head * cfg.d_rel)?,
                sinks: alloc_f32(&device, cfg.n_head)?,
                gate_logits: alloc_f32(&device, q_dim)?,
                attn_out: alloc_f32(&device, q_dim)?,
                wo_out: alloc_f32(&device, cfg.n_embd)?,
                ffn_in: alloc_f32(&device, cfg.n_embd)?,
                ffn_normed: alloc_f32(&device, cfg.n_embd)?,
                exp_ids: alloc_bytes(&device, cfg.n_expert_used * 4)?,
                exp_weights: alloc_f32(&device, cfg.n_expert_used)?,
                moe_hidden: alloc_f32(&device, cfg.n_expert_used * cfg.n_ff_exp)?,
                moe_out: alloc_f32(&device, cfg.n_embd)?,
                dummy_f32: alloc_f32(&device, 4)?,
                partial_vals: alloc_f32(&device, lm_stage1_groups)?,
                partial_idx: alloc_bytes(&device, lm_stage1_groups * 4)?,
                out_token: alloc_bytes(&device, 4)?,
            };

            Ok(Self {
                queue,
                cfg,
                psos,
                token_embd,
                token_embd_norm,
                output_weight,
                output_norm,
                output_res_query,
                layers,
                loop_layers,
                slots,
                scratch,
                seq_pos: 0,
                lm_stage1_groups,
            })
        }

        /// Resets all 48 KV and causal short-convolution states to position 0.
        pub fn reset_state(&mut self) {
            for s in &self.slots {
                zero_buffer(&s.k_conv_hist);
                zero_buffer(&s.v_conv_hist);
                zero_buffer(&s.attn_post_hist);
                zero_buffer(&s.ffn_post_hist);
            }
            self.seq_pos = 0;
        }

        /// Returns the current sequence position cached in the session.
        #[must_use]
        pub fn seq_pos(&self) -> usize {
            self.seq_pos
        }

        /// Prefills a batch of prompt tokens in a single `MTLCommandBuffer` (skipping LM head).
        pub fn prefill_tokens_batch(&mut self, token_ids: &[u32]) -> Result<(), String> {
            if token_ids.is_empty() {
                return Ok(());
            }
            // Process in chunks of up to 16 tokens per command buffer to keep GPU responsive.
            for chunk in token_ids.chunks(16) {
                if self.seq_pos + chunk.len() > self.cfg.max_seq_len {
                    return Err("Inkling2 session exceeded max_seq_len".to_string());
                }
                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "commandBuffer returned nil".to_string())?;
                // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
                let encoder: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
                let encoder = encoder.ok_or_else(|| {
                    "computeCommandEncoderWithDispatchType returned nil".to_string()
                })?;

                for &tok in chunk {
                    self.encode_full_step(&encoder, tok, self.seq_pos, false);
                    self.seq_pos += 1;
                    memory_barrier(&encoder);
                }
                // SAFETY: `encoder` is active.
                unsafe {
                    let _: () = msg_send![&*encoder, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            }
            Ok(())
        }

        /// Executes one token forward pass through all 48 effective layers + 200K LM head
        /// + GPU Argmax in a single concurrent `MTLCommandBuffer`.
        pub fn step_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
            if self.seq_pos >= self.cfg.max_seq_len {
                return Err("Inkling2 session exceeded max_seq_len".to_string());
            }
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            self.encode_full_step(&encoder, token_id, self.seq_pos, true);
            self.seq_pos += 1;

            // SAFETY: `encoder` is active.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            Ok(read_u32_first(&self.scratch.out_token))
        }

        fn encode_copy(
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
        fn encode_rmsnorm(
            &self,
            encoder: &AnyObject,
            src: &MtlBuf,
            src_byte_off: usize,
            gamma: Option<&MtlBuf>,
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
            let g_buf = gamma.unwrap_or(&self.scratch.dummy_f32);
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
                    msg_send![encoder, setBuffer: &**g_buf, offset: 0_usize, atIndex: 1_usize];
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
        fn encode_mix_depth(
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
        fn encode_gemv_q8(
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
        fn encode_gemv_f32(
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
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.gemv_f32];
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

        fn encode_loop_control(
            &self,
            encoder: &AnyObject,
            cur_buf: &MtlBuf,
            cur_float_off: usize,
            msg_float_off: usize,
            ll: &GpuInk2LoopLayer,
            ctrl_idx: usize,
        ) {
            let p = Ink2LoopApplyParams {
                n_embd: self.cfg.n_embd as u32,
                rank: self.cfg.loop_gate_rank as u32,
                cur_off: cur_float_off as u32,
                msg_off: msg_float_off as u32,
            };
            let tg_pair = MtlSize {
                width: 2,
                height: 1,
                depth: 1,
            };
            let tptg_pair = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.rmsnorm_pair];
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
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2LoopApplyParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_pair, threadsPerThreadgroup: tptg_pair];
            }
            memory_barrier(encoder);
            self.encode_gemv_f32(
                encoder,
                &self.scratch.ctrl_pair,
                0,
                &ll.ctrl_down[ctrl_idx],
                &self.scratch.ctrl_h,
                2 * self.cfg.n_embd,
                self.cfg.loop_gate_rank,
            );
            memory_barrier(encoder);

            let tg_app = MtlSize {
                width: self.cfg.n_embd.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg_app = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive through command buffer completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.loop_ctrl_apply];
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
                    setBuffer: &*self.scratch.ctrl_h,
                    offset: 0_usize,
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*ll.ctrl_gain[ctrl_idx],
                    offset: 0_usize,
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*ll.ctrl_forget[ctrl_idx],
                    offset: 0_usize,
                    atIndex: 4_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2LoopApplyParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_app, threadsPerThreadgroup: tptg_app];
            }
        }

        fn encode_full_step(
            &self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
            compute_argmax: bool,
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
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.token_embd,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.token_embd_norm,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.cur,
                    offset: 0_usize,
                    atIndex: 2_usize
                ];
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
                self.encode_layer(encoder, ip, ip, pos, tau, &mut n_blocks, None);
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
                    if pass == 0 {
                        self.encode_layer(encoder, slot, ip, pos, tau, &mut n_blocks, None);
                    } else {
                        let ll = &self.loop_layers[ip - start];
                        self.encode_mix_depth(
                            encoder,
                            &self.scratch.bank_norm,
                            n_bank,
                            &self.scratch.bank_out,
                            &ll.msg_query,
                            4,
                            &self.scratch.loop_msgs,
                        );
                        memory_barrier(encoder);
                        self.encode_layer(encoder, slot, ip, pos, tau, &mut n_blocks, Some(ll));
                    }
                }
            }

            for ip in end..n_phys {
                self.encode_layer(encoder, ip, ip, pos, tau, &mut n_blocks, None);
            }

            if !compute_argmax {
                return;
            }

            // Final output_res_query depth mix -> output_norm -> Q8_0 LM head + softcap + 2-stage Argmax.
            self.encode_mix_depth(
                encoder,
                &self.scratch.blocks_norm,
                n_blocks,
                &self.scratch.cur,
                &self.output_res_query,
                1,
                &self.scratch.ffn_in,
            );
            memory_barrier(encoder);
            self.encode_rmsnorm(
                encoder,
                &self.scratch.ffn_in,
                0,
                Some(&self.output_norm),
                &self.scratch.ffn_normed,
                0,
                self.cfg.rms_norm_eps,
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
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.lmhead_q8_argmax1];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.ffn_normed,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.output_weight,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.partial_vals,
                    offset: 0_usize,
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.partial_idx,
                    offset: 0_usize,
                    atIndex: 3_usize
                ];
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
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.partial_vals,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.partial_idx,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.scratch.out_token,
                    offset: 0_usize,
                    atIndex: 2_usize
                ];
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

        #[allow(clippy::too_many_arguments)]
        fn encode_layer(
            &self,
            encoder: &AnyObject,
            slot_idx: usize,
            ip: usize,
            pos: usize,
            tau: f32,
            n_blocks: &mut usize,
            loop_layer: Option<&GpuInk2LoopLayer>,
        ) {
            let layer = &self.layers[ip];
            let slot = &self.slots[slot_idx];
            let n_embd = self.cfg.n_embd;
            let n_embd_bytes = n_embd * core::mem::size_of::<f32>();
            let q_dim = self.cfg.n_head * self.cfg.head_dim;
            let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
            let eps = self.cfg.rms_norm_eps;

            // Save inp_sa = cur concurrently with attn_res_query mix (if present).
            self.encode_copy(
                encoder,
                &self.scratch.cur,
                0,
                &self.scratch.inp_sa,
                0,
                n_embd,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_mix_depth(
                    encoder,
                    &self.scratch.blocks_norm,
                    *n_blocks,
                    &self.scratch.cur,
                    rq,
                    nq,
                    &self.scratch.attn_in,
                );
            } else {
                self.encode_copy(
                    encoder,
                    &self.scratch.cur,
                    0,
                    &self.scratch.attn_in,
                    0,
                    n_embd,
                );
            }
            memory_barrier(encoder);

            // For SWA with loop_layer, replicate attn_in[0] into [1] and [2] before per-branch control.
            if layer.is_swa && loop_layer.is_some() {
                self.encode_copy(
                    encoder,
                    &self.scratch.attn_in,
                    0,
                    &self.scratch.attn_in,
                    n_embd,
                    n_embd,
                );
                self.encode_copy(
                    encoder,
                    &self.scratch.attn_in,
                    0,
                    &self.scratch.attn_in,
                    2 * n_embd,
                    n_embd,
                );
                memory_barrier(encoder);
            }

            if let Some(ll) = loop_layer {
                for j in 0..3 {
                    self.encode_loop_control(
                        encoder,
                        &self.scratch.attn_in,
                        j * n_embd,
                        j * n_embd,
                        ll,
                        j,
                    );
                    memory_barrier(encoder);
                }
            }

            // Attention input RMSNorms (concurrent!).
            let (k_in_off, v_in_off) = if layer.is_swa {
                let norm_w = layer.attn_norm_swa.as_ref();
                if loop_layer.is_some() {
                    for j in 0..3 {
                        self.encode_rmsnorm(
                            encoder,
                            &self.scratch.attn_in,
                            j * n_embd_bytes,
                            norm_w,
                            &self.scratch.attn_normed,
                            j * n_embd,
                            eps,
                        );
                    }
                    (n_embd_bytes, 2 * n_embd_bytes)
                } else {
                    self.encode_rmsnorm(
                        encoder,
                        &self.scratch.attn_in,
                        0,
                        norm_w,
                        &self.scratch.attn_normed,
                        0,
                        eps,
                    );
                    (0, 0)
                }
            } else {
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.attn_in,
                    0,
                    layer.attn_q_inp_norm.as_ref(),
                    &self.scratch.attn_normed,
                    0,
                    eps,
                );
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.attn_in,
                    n_embd_bytes,
                    layer.attn_k_inp_norm.as_ref(),
                    &self.scratch.attn_normed,
                    n_embd,
                    eps,
                );
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.attn_in,
                    2 * n_embd_bytes,
                    layer.attn_v_inp_norm.as_ref(),
                    &self.scratch.attn_normed,
                    2 * n_embd,
                    eps,
                );
                (n_embd_bytes, 2 * n_embd_bytes)
            };
            memory_barrier(encoder);

            // Concurrent Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_normed,
                0,
                &layer.wq,
                &self.scratch.q_buf,
                n_embd,
                q_dim,
            );
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_normed,
                k_in_off,
                &layer.wk,
                &self.scratch.k_raw,
                n_embd,
                kv_dim,
            );
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_normed,
                v_in_off,
                &layer.wv,
                &self.scratch.v_raw,
                n_embd,
                kv_dim,
            );
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_normed,
                0,
                &layer.attn_rel,
                &self.scratch.r_buf,
                n_embd,
                self.cfg.n_head * self.cfg.d_rel,
            );
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_normed,
                0,
                &layer.wqkv_gate,
                &self.scratch.gate_logits,
                n_embd,
                q_dim,
            );
            self.encode_gemv_f32(
                encoder,
                &self.scratch.attn_normed,
                0,
                &layer.attn_sink_proj,
                &self.scratch.sinks,
                n_embd,
                self.cfg.n_head,
            );
            let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
            if let Some(ref kp) = layer.attn_k_conv_proj {
                self.encode_gemv_f32(
                    encoder,
                    &self.scratch.attn_normed,
                    k_in_off,
                    kp,
                    &self.scratch.k_dyn,
                    n_embd,
                    dyn_dim,
                );
            }
            if let Some(ref vp) = layer.attn_v_conv_proj {
                self.encode_gemv_f32(
                    encoder,
                    &self.scratch.attn_normed,
                    v_in_off,
                    vp,
                    &self.scratch.v_dyn,
                    n_embd,
                    dyn_dim,
                );
            }
            memory_barrier(encoder);

            // Concurrent: K shortconv+clip+store, V shortconv+norm+store, Q/R clip+tau.
            let kv_slot = if slot.is_swa {
                pos % slot.capacity
            } else {
                pos
            };
            let cache_len = (pos + 1).min(slot.capacity);
            let has_dyn = u32::from(!layer.is_swa);
            let sc_k_p = Ink2ShortConvKParams {
                kv_dim: kv_dim as u32,
                head_dim: self.cfg.head_dim as u32,
                n_head_kv: self.cfg.n_head_kv as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                has_dyn,
                kv_slot: kv_slot as u32,
                pos: pos as u32,
                qk_clip: self.cfg.qk_clip,
            };
            let sc_v_p = Ink2ShortConvVParams {
                kv_dim: kv_dim as u32,
                head_dim: self.cfg.head_dim as u32,
                n_head_kv: self.cfg.n_head_kv as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                has_dyn,
                kv_slot: kv_slot as u32,
                eps,
                _pad0: 0,
            };
            let qr_p = Ink2QRClipParams {
                n_head: self.cfg.n_head as u32,
                head_dim: self.cfg.head_dim as u32,
                d_rel: self.cfg.d_rel as u32,
                qk_clip: self.cfg.qk_clip,
                rel_clip: self.cfg.rel_clip,
                tau: if layer.is_swa { 1.0_f32 } else { tau },
                _pad0: 0,
                _pad1: 0,
            };
            let tg_kv = MtlSize {
                width: self.cfg.n_head_kv,
                height: 1,
                depth: 1,
            };
            let tg_q = MtlSize {
                width: self.cfg.n_head,
                height: 1,
                depth: 1,
            };
            let tptg128 = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_k_clip_store];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.k_raw, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.k_dyn, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2ShortConvKParams>(),
                    atIndex: 6_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_v_norm_store];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.v_raw, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.v_dyn, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2ShortConvVParams>(),
                    atIndex: 5_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.q_r_clip_tau];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.r_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2QRClipParams>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_q, threadsPerThreadgroup: tptg128];
            }
            memory_barrier(encoder);

            // Fused GQA + relative bias + zero sink + sigmoid output gate.
            let attn_p = Ink2AttnParams {
                n_head: self.cfg.n_head as u32,
                n_head_kv: self.cfg.n_head_kv as u32,
                head_dim: self.cfg.head_dim as u32,
                d_rel: self.cfg.d_rel as u32,
                rel_extent: (if layer.is_swa {
                    self.cfg.sliding_window
                } else {
                    self.cfg.rel_extent
                }) as u32,
                cache_len: cache_len as u32,
                pos: pos as u32,
                qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.gqa_rel_sink_gate];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.r_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.sinks, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.gate_logits, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.attn_out, offset: 0_usize, atIndex: 8_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2AttnParams>(),
                    atIndex: 9_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_q, threadsPerThreadgroup: tptg128];
            }
            memory_barrier(encoder);

            // W_o projection -> post-attention short conv + block residual boundary.
            self.encode_gemv_q8(
                encoder,
                &self.scratch.attn_out,
                0,
                &layer.wo,
                &self.scratch.wo_out,
                q_dim,
                n_embd,
            );
            let is_block_start = ip % self.cfg.attn_res_block_size == 0;
            if is_block_start {
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.inp_sa,
                    0,
                    None,
                    &self.scratch.blocks_norm,
                    *n_blocks * n_embd,
                    1e-6_f32,
                );
                *n_blocks += 1;
            }
            memory_barrier(encoder);

            let post_a_p = Ink2PostConvParams {
                n_embd: n_embd as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                add_res: u32::from(!is_block_start),
                _pad0: 0,
            };
            let tg_emb = MtlSize {
                width: n_embd.div_ceil(256),
                height: 1,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_post_res];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.wo_out, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.inp_sa, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_inp, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&post_a_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2PostConvParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);

            // MoE FFN depth mix -> optional loop ctrl[3] -> ffn_norm -> router -> MoE -> ffn_post_conv + res.
            self.encode_mix_depth(
                encoder,
                &self.scratch.blocks_norm,
                *n_blocks,
                &self.scratch.ffn_inp,
                &layer.ffn_res_query,
                1,
                &self.scratch.ffn_in,
            );
            memory_barrier(encoder);
            if let Some(ll) = loop_layer {
                self.encode_loop_control(encoder, &self.scratch.ffn_in, 0, 3 * n_embd, ll, 3);
                memory_barrier(encoder);
            }
            self.encode_rmsnorm(
                encoder,
                &self.scratch.ffn_in,
                0,
                Some(&layer.ffn_norm),
                &self.scratch.ffn_normed,
                0,
                eps,
            );
            memory_barrier(encoder);

            // Router Top-K sigmoid+bias.
            let rt_p = Ink2RouterParams {
                n_embd: n_embd as u32,
                n_expert: self.cfg.n_expert as u32,
                top_k: self.cfg.n_expert_used as u32,
                has_bias: u32::from(layer.exp_probs_b.is_some()),
                weight_scale: self.cfg.expert_weights_scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let bias_buf = layer
                .exp_probs_b
                .as_ref()
                .unwrap_or(&self.scratch.dummy_f32);
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.router_sigmoid_topk];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_inp, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_weights, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2RouterParams>(),
                    atIndex: 5_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);

            // Fused Gate+Up + SITU (2 rows/TG = 64 threads for high occupancy).
            let (gu_pso, gu_blocks) = match layer.ffn_gate_up_kind {
                Ink2MoeQuantKind::Nvfp4 => (&self.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64)),
                Ink2MoeQuantKind::Q5K => (&self.psos.moe_gate_up_q5_k, n_embd.div_ceil(256)),
                Ink2MoeQuantKind::Q80 => (&self.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64)),
            };
            let gu_p = Ink2MoeGateUpParams {
                in_dim: n_embd as u32,
                n_ff: self.cfg.n_ff_exp as u32,
                blocks: gu_blocks as u32,
                top_k: self.cfg.n_expert_used as u32,
                situ_beta: self.cfg.situ_beta,
                situ_linear_beta: self.cfg.situ_linear_beta,
                _pad0: 0,
                _pad1: 0,
            };
            let tg_gu = MtlSize {
                width: self.cfg.n_ff_exp.div_ceil(2),
                height: self.cfg.n_expert_used,
                depth: 1,
            };
            let tptg32x2 = MtlSize {
                width: 32,
                height: 2,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_hidden, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MoeGateUpParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_gu, threadsPerThreadgroup: tptg32x2];
            }
            memory_barrier(encoder);

            // MoE Down weighted sum (2 rows/TG = 64 threads for high occupancy).
            let (dn_pso, dn_blocks) = match layer.ffn_down_kind {
                Ink2MoeQuantKind::Nvfp4 => {
                    (&self.psos.moe_down_nvfp4, self.cfg.n_ff_exp.div_ceil(64))
                }
                Ink2MoeQuantKind::Q80 => (&self.psos.moe_down_q8_0, self.cfg.n_ff_exp.div_ceil(32)),
                Ink2MoeQuantKind::Q5K => {
                    (&self.psos.moe_down_nvfp4, self.cfg.n_ff_exp.div_ceil(64))
                }
            };
            let dn_p = Ink2MoeDownParams {
                in_dim: self.cfg.n_ff_exp as u32,
                out_dim: n_embd as u32,
                blocks: dn_blocks as u32,
                top_k: self.cfg.n_expert_used as u32,
            };
            let tg_dn = MtlSize {
                width: n_embd.div_ceil(2),
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_weights, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_out, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MoeDownParams>(),
                    atIndex: 6_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_dn, threadsPerThreadgroup: tptg32x2];
            }
            memory_barrier(encoder);

            // FFN post short conv + residual add -> scratch.cur.
            let post_f_p = Ink2PostConvParams {
                n_embd: n_embd as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                add_res: 1,
                _pad0: 0,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_post_res];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_out, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_inp, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.cur, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&post_f_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2PostConvParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(encoder);
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use super::{Inkling2ModelUpload, validate_upload};

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub struct MetalResidentInkling2Session;

    impl MetalResidentInkling2Session {
        pub fn new(upload: Inkling2ModelUpload) -> Result<Self, String> {
            validate_upload(&upload)?;
            Err(
                "MetalResidentInkling2Session requires macOS/iOS with feature = \"metal\""
                    .to_string(),
            )
        }
        pub fn reset_state(&mut self) {}
        #[must_use]
        pub fn seq_pos(&self) -> usize {
            0
        }
        pub fn prefill_tokens_batch(&mut self, _token_ids: &[u32]) -> Result<(), String> {
            Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
        }
        pub fn step_token_argmax(&mut self, _token_id: u32) -> Result<u32, String> {
            Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
        }
    }
}

pub use imp::MetalResidentInkling2Session;

#[cfg(test)]
#[path = "metal_inkling2_resident_tests.rs"]
mod tests;
