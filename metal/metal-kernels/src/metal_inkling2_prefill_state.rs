//! State, parameter structs, dynamic global KV growth, and bit-exact GPU-blit
//! LCP checkpoint/rollback for `MetalResidentInkling2Session`.

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
};

use crate::metal_gpu_exec::imp::{
    check_command_buffer_status, compile_library, compile_library_metal4, pipeline_from_library,
    supports_metal4_nax,
};
use crate::metal_inkling2_dspark::MetalInkling2DsparkDrafter;
use crate::metal_inkling2_prefill_msl::{
    DEFAULT_INK2_PREFILL_TILE, MAX_INK2_PREFILL_BATCH, build_inkling2_prefill_msl_source,
};
use crate::metal_inkling2_resident_types::MAX_INK2_RES_BLOCKS;

use super::super::imp::{
    MetalResidentInkling2Session, MtlBuf, MtlPso, alloc_bytes, alloc_f32, fill_u32_buffer,
};

/// Initial physical GPU KV capacity per global attention slot; grows dynamically 2x on demand
/// via GPU blit up to `cfg.max_seq_len` (default 500K) so 32 GB Macs never OOM at startup.
pub(in super::super) const INK2_INITIAL_GLOBAL_KV_CAP: usize = 16_384;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PEmbdParams {
    pub(super) n_embd: u32,
    pub(super) blocks: u32,
    pub(super) batch_m: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PCopyParams {
    pub(super) src_stride: u32,
    pub(super) dst_stride: u32,
    pub(super) src_off: u32,
    pub(super) dst_off: u32,
    pub(super) count: u32,
    pub(super) batch_m: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PRmsNormParams {
    pub(super) n_embd: u32,
    pub(super) src_stride: u32,
    pub(super) src_off: u32,
    pub(super) dst_stride: u32,
    pub(super) dst_off: u32,
    pub(super) batch_m: u32,
    pub(super) eps: f32,
    pub(super) has_gamma: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PMixDepthParams {
    pub(super) n_embd: u32,
    pub(super) n_blocks: u32,
    pub(super) n_queries: u32,
    pub(super) batch_m: u32,
    pub(super) blocks_tok_stride: u32,
    pub(super) out_tok_stride: u32,
    pub(super) gamma_stride: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PLoopPairParams {
    pub(super) n_embd: u32,
    pub(super) n_branches: u32,
    pub(super) cur_tok_stride: u32,
    pub(super) cur_base: u32,
    pub(super) msg_tok_stride: u32,
    pub(super) msg_base: u32,
    pub(super) batch_m: u32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PLoopApplyParams {
    pub(super) n_embd: u32,
    pub(super) rank: u32,
    pub(super) cur_tok_stride: u32,
    pub(super) cur_off: u32,
    pub(super) msg_tok_stride: u32,
    pub(super) msg_off: u32,
    pub(super) h_tok_stride: u32,
    pub(super) batch_m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PGemmParams {
    pub(super) in_dim: u32,
    pub(super) out_dim: u32,
    pub(super) blocks: u32,
    pub(super) batch_m: u32,
    pub(super) x_tok_stride: u32,
    pub(super) x_off: u32,
    pub(super) out_tok_stride: u32,
    pub(super) out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PShortConvKParams {
    pub(super) kv_dim: u32,
    pub(super) head_dim: u32,
    pub(super) n_head_kv: u32,
    pub(super) n_conv: u32,
    pub(super) hist_stride: u32,
    pub(super) has_dyn: u32,
    pub(super) start_pos: u32,
    pub(super) capacity: u32,
    pub(super) is_swa: u32,
    pub(super) batch_m: u32,
    pub(super) qk_clip: f32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PShortConvVParams {
    pub(super) kv_dim: u32,
    pub(super) head_dim: u32,
    pub(super) n_head_kv: u32,
    pub(super) n_conv: u32,
    pub(super) hist_stride: u32,
    pub(super) has_dyn: u32,
    pub(super) start_pos: u32,
    pub(super) capacity: u32,
    pub(super) is_swa: u32,
    pub(super) batch_m: u32,
    pub(super) eps: f32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PQRClipParams {
    pub(super) n_head: u32,
    pub(super) head_dim: u32,
    pub(super) d_rel: u32,
    pub(super) batch_m: u32,
    pub(super) start_pos: u32,
    pub(super) is_swa: u32,
    pub(super) qk_clip: f32,
    pub(super) rel_clip: f32,
    pub(super) log_scale_alpha: f32,
    pub(super) log_scale_floor: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PAttnParams {
    pub(super) n_head: u32,
    pub(super) n_head_kv: u32,
    pub(super) head_dim: u32,
    pub(super) d_rel: u32,
    pub(super) rel_extent: u32,
    pub(super) cache_len: u32,
    pub(super) start_pos: u32,
    pub(super) window_limit: u32,
    pub(super) batch_m: u32,
    pub(super) qk_scale: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PPostConvParams {
    pub(super) out_dim: u32,
    pub(super) batch_m: u32,
    pub(super) n_conv: u32,
    pub(super) hist_stride: u32,
    pub(super) add_res: u32,
    pub(super) top_k: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PRouterGroupParams {
    pub(super) n_expert: u32,
    pub(super) top_k: u32,
    pub(super) has_bias: u32,
    pub(super) batch_m: u32,
    pub(super) max_batch: u32,
    pub(super) weight_scale: f32,
    pub(super) tile_size: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PMoeGateUpParams {
    pub(super) in_dim: u32,
    pub(super) n_ff: u32,
    pub(super) blocks: u32,
    pub(super) top_k: u32,
    pub(super) max_batch: u32,
    pub(super) situ_beta: f32,
    pub(super) situ_linear_beta: f32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2PMoeDownParams {
    pub(super) in_dim: u32,
    pub(super) out_dim: u32,
    pub(super) blocks: u32,
    pub(super) top_k: u32,
    pub(super) max_batch: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

pub(super) struct Ink2PrefillPipelines {
    pub(super) gemm_q8_0: MtlPso,
    pub(super) gemm64_q8_0: MtlPso,
    pub(super) gemm64_q8_0_pair: MtlPso,
    pub(super) gemm_f16: MtlPso,
    pub(super) gemm64_f16: MtlPso,
    pub(super) loop_ctrl_apply_f16: MtlPso,
    pub(super) loop_ctrl_apply64_f16: MtlPso,
    pub(super) shortconv_k_clip_store: MtlPso,
    pub(super) shortconv_v_norm_store: MtlPso,
    pub(super) commit_conv_ring: MtlPso,
    pub(super) flash_gqa_rel_sink_gate: MtlPso,
    pub(super) postconv_res: MtlPso,
    pub(super) router_topk_assign: MtlPso,
    pub(super) router_pack_tiles: MtlPso,
    pub(super) moe_gate_up_nvfp4: MtlPso,
    pub(super) moe_gate_up_nvfp4_mm: MtlPso,
    pub(super) moe_gate_up_q5_k: MtlPso,
    pub(super) moe_gate_up_q5_k_mm: MtlPso,
    pub(super) moe_down_nvfp4: MtlPso,
    pub(super) moe_down_nvfp4_mm: MtlPso,
    pub(super) moe_down_q8_0: MtlPso,
    pub(super) moe_down_q8_0_mm: MtlPso,
    pub(super) moe_reduce_sum: MtlPso,
}

pub(super) struct Ink2PrefillScratch {
    pub(super) max_m: usize,
    pub(super) token_ids: MtlBuf,
    pub(super) cur: MtlBuf,
    pub(super) inp_sa: MtlBuf,
    pub(super) ffn_inp: MtlBuf,
    pub(super) prelude: MtlBuf,
    pub(super) bank_out: MtlBuf,
    pub(super) blocks_norm: MtlBuf,
    pub(super) prelude_blocks: MtlBuf,
    pub(super) bank_norm: MtlBuf,
    pub(super) attn_in: MtlBuf,
    pub(super) attn_normed: MtlBuf,
    pub(super) loop_msgs: MtlBuf,
    pub(super) ctrl_pair: MtlBuf,
    pub(super) ctrl_h: MtlBuf,
    pub(super) q_buf: MtlBuf,
    pub(super) k_raw: MtlBuf,
    pub(super) v_raw: MtlBuf,
    pub(super) k_dyn: MtlBuf,
    pub(super) v_dyn: MtlBuf,
    pub(super) r_buf: MtlBuf,
    pub(super) sinks: MtlBuf,
    pub(super) gate_logits: MtlBuf,
    pub(super) attn_out: MtlBuf,
    pub(super) wo_out: MtlBuf,
    pub(super) ffn_in: MtlBuf,
    pub(super) ffn_normed: MtlBuf,
    pub(super) router_logits: MtlBuf,
    pub(super) exp_counts: MtlBuf,
    pub(super) tile_count: MtlBuf,
    pub(super) tile_meta: MtlBuf,
    pub(super) exp_tok: MtlBuf,
    pub(super) exp_slot: MtlBuf,
    pub(super) exp_weight: MtlBuf,
    pub(super) moe_hidden: MtlBuf,
    pub(super) moe_down_parts: MtlBuf,
    pub(super) taps_out: MtlBuf,
}

pub(in super::super) struct Ink2PrefillState {
    pub(super) psos: Ink2PrefillPipelines,
    pub(super) scratch: Ink2PrefillScratch,
    pub(super) tile_m: usize,
}

/// Reusable GPU-resident bit-exact checkpoint of all 48 slots' short-conv rings,
/// all SWA slots' KV/pos rings, and optional DSpark `f_rnn_last` at `pos`.
///
/// Global KV slots and DSpark's context KV caches are linear `[0..max_seq_len]` so
/// positions `< pos` are never overwritten by subsequent decoding; rolling back only
/// restores this snapshot via one `MTLBlitCommandEncoder` (< 0.5 ms) and clears global
/// `pos_cache[pos..old_seq_pos]`.
pub struct Inkling2PrefixCheckpoint {
    pos: usize,
    conv_pack: MtlBuf,
    swa_kv_pack: MtlBuf,
    dspark_f_rnn: Option<MtlBuf>,
}

// SAFETY: Metal buffers are thread-safe; checkpoint access is synchronized by session mutex.
unsafe impl Send for Inkling2PrefixCheckpoint {}

impl Inkling2PrefixCheckpoint {
    /// Returns the sequence position captured by this checkpoint.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }
}

pub(super) fn resolve_prefill_tile_m_for_device(device: &ProtocolObject<dyn MTLDevice>) -> usize {
    if let Some(explicit) = std::env::var("TV_INKLING2_PREFILL_TILE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| (1..=MAX_INK2_PREFILL_BATCH).contains(&v))
    {
        return explicit;
    }
    // Auto-tune tile size across M1..M5 RAM tiers:
    // - <= 24 GB (< 20 GiB GPU budget): B=256 to avoid paging pressure.
    // - 32 GB (< 44 GiB GPU budget, e.g. M2 Max 32 GB): B=1024 (64 tok/expert avg, 2x fewer weight reads).
    // - 64 GB+ (>= 44 GiB GPU budget, e.g. M5 Max 128 GB): B=2048 (128 tok/expert avg, 4x fewer weight reads).
    let ws = device.recommendedMaxWorkingSetSize();
    if ws > 0 && ws < 20_u64 * 1024 * 1024 * 1024 {
        256
    } else if ws >= 44_u64 * 1024 * 1024 * 1024 {
        MAX_INK2_PREFILL_BATCH
    } else {
        DEFAULT_INK2_PREFILL_TILE
    }
}

pub(super) fn init_prefill_state(
    device: &ProtocolObject<dyn MTLDevice>,
    cfg: &super::super::Inkling2ResidentConfig,
) -> Result<Ink2PrefillState, String> {
    let want_m4 = supports_metal4_nax(device);
    let (lib, used_m4) = if want_m4 {
        let msl_m4 = build_inkling2_prefill_msl_source(true);
        match compile_library_metal4(device, &msl_m4) {
            Ok(l) => (l, true),
            Err(_) => {
                let msl = build_inkling2_prefill_msl_source(false);
                (
                    compile_library(device, &msl)
                        .map_err(|e| format!("Inkling2 prefill MSL compile failed: {e:?}"))?,
                    false,
                )
            }
        }
    } else {
        let msl = build_inkling2_prefill_msl_source(false);
        (
            compile_library(device, &msl)
                .map_err(|e| format!("Inkling2 prefill MSL compile failed: {e:?}"))?,
            false,
        )
    };
    if std::env::var("TV_INKLING2_PROFILE")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(0)
        > 0
    {
        eprintln!(
            "[ink2-prefill] init tile_m={} metal4_nax={}",
            resolve_prefill_tile_m_for_device(device),
            used_m4
        );
    }
    let pso = |name: &str| {
        pipeline_from_library(device, &lib, name)
            .map_err(|e| format!("Inkling2 prefill PSO `{name}` failed: {e:?}"))
    };
    let psos = Ink2PrefillPipelines {
        gemm_q8_0: pso("tv_ink2p_gemm_q8_0")?,
        gemm64_q8_0: pso("tv_ink2p_gemm64_q8_0")?,
        gemm64_q8_0_pair: pso("tv_ink2p_gemm64_q8_0_pair")?,
        gemm_f16: pso("tv_ink2p_gemm_f16")?,
        gemm64_f16: pso("tv_ink2p_gemm64_f16")?,
        loop_ctrl_apply_f16: pso("tv_ink2p_loop_ctrl_apply_f16")?,
        loop_ctrl_apply64_f16: pso("tv_ink2p_loop_ctrl_apply64_f16")?,
        shortconv_k_clip_store: pso("tv_ink2p_shortconv_k_clip_store")?,
        shortconv_v_norm_store: pso("tv_ink2p_shortconv_v_norm_store")?,
        commit_conv_ring: pso("tv_ink2p_commit_conv_ring")?,
        flash_gqa_rel_sink_gate: pso("tv_ink2p_flash_gqa_rel_sink_gate")?,
        postconv_res: pso("tv_ink2p_postconv_res")?,
        router_topk_assign: pso("tv_ink2p_router_topk_assign")?,
        router_pack_tiles: pso("tv_ink2p_router_pack_tiles")?,
        moe_gate_up_nvfp4: pso("tv_ink2p_moe_gate_up_nvfp4")?,
        moe_gate_up_nvfp4_mm: pso("tv_ink2p_moe_gate_up_nvfp4_mm")?,
        moe_gate_up_q5_k: pso("tv_ink2p_moe_gate_up_q5_k")?,
        moe_gate_up_q5_k_mm: pso("tv_ink2p_moe_gate_up_q5_k_mm")?,
        moe_down_nvfp4: pso("tv_ink2p_moe_down_nvfp4")?,
        moe_down_nvfp4_mm: pso("tv_ink2p_moe_down_nvfp4_mm")?,
        moe_down_q8_0: pso("tv_ink2p_moe_down_q8_0")?,
        moe_down_q8_0_mm: pso("tv_ink2p_moe_down_q8_0_mm")?,
        moe_reduce_sum: pso("tv_ink2p_moe_reduce_sum")?,
    };

    if std::env::var("TV_INKLING2_PROFILE")
        .ok()
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false)
    {
        eprintln!(
            "[ink2p-pso maxTPTG] gemm64_q8={} gemm64_f16={} gu_fp4_mm={} gu_q5k_mm={} dn_fp4_mm={} dn_q8_mm={} flash_gqa={}",
            psos.gemm64_q8_0.maxTotalThreadsPerThreadgroup(),
            psos.gemm64_f16.maxTotalThreadsPerThreadgroup(),
            psos.moe_gate_up_nvfp4_mm.maxTotalThreadsPerThreadgroup(),
            psos.moe_gate_up_q5_k_mm.maxTotalThreadsPerThreadgroup(),
            psos.moe_down_nvfp4_mm.maxTotalThreadsPerThreadgroup(),
            psos.moe_down_q8_0_mm.maxTotalThreadsPerThreadgroup(),
            psos.flash_gqa_rel_sink_gate.maxTotalThreadsPerThreadgroup(),
        );
    }

    let tile_m = resolve_prefill_tile_m_for_device(device);
    let m = tile_m;
    let n_embd = cfg.n_embd;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let r_dim = cfg.n_head * cfg.d_rel;
    let dyn_dim = cfg.shortconv_l_cache * cfg.n_head_kv;
    let exp_list_cap = cfg.n_expert.max(1) * m;

    let max_tiles_cap = (m * cfg.n_expert_used)
        .min(cfg.n_expert + (m * cfg.n_expert_used) / 4)
        .max(1);
    let exp_counts = alloc_bytes(device, 256 * 4)?;
    fill_u32_buffer(&exp_counts, 0);
    let scratch = Ink2PrefillScratch {
        max_m: m,
        token_ids: alloc_bytes(device, m * 4)?,
        cur: alloc_f32(device, m * n_embd)?,
        inp_sa: alloc_f32(device, m * n_embd)?,
        ffn_inp: alloc_f32(device, m * n_embd)?,
        prelude: alloc_f32(device, m * n_embd)?,
        bank_out: alloc_f32(device, m * n_embd)?,
        blocks_norm: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * n_embd)?,
        prelude_blocks: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * n_embd)?,
        bank_norm: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * n_embd)?,
        attn_in: alloc_f32(device, m * 3 * n_embd)?,
        attn_normed: alloc_f32(device, m * 3 * n_embd)?,
        loop_msgs: alloc_f32(device, m * 4 * n_embd)?,
        ctrl_pair: alloc_f32(device, m * 3 * 2 * n_embd)?,
        ctrl_h: alloc_f32(device, m * 3 * cfg.loop_gate_rank)?,
        q_buf: alloc_f32(device, m * q_dim)?,
        k_raw: alloc_f32(device, m * kv_dim)?,
        v_raw: alloc_f32(device, m * kv_dim)?,
        k_dyn: alloc_f32(device, m * dyn_dim)?,
        v_dyn: alloc_f32(device, m * dyn_dim)?,
        r_buf: alloc_f32(device, m * r_dim)?,
        sinks: alloc_f32(device, m * cfg.n_head)?,
        gate_logits: alloc_f32(device, m * q_dim)?,
        attn_out: alloc_f32(device, m * q_dim)?,
        wo_out: alloc_f32(device, m * n_embd)?,
        ffn_in: alloc_f32(device, m * n_embd)?,
        ffn_normed: alloc_f32(device, m * n_embd)?,
        router_logits: alloc_f32(device, m * cfg.n_expert)?,
        exp_counts,
        tile_count: alloc_bytes(device, 4)?,
        tile_meta: alloc_bytes(device, max_tiles_cap * 4)?,
        exp_tok: alloc_bytes(device, exp_list_cap * 4)?,
        exp_slot: alloc_bytes(device, exp_list_cap * 4)?,
        exp_weight: alloc_f32(device, exp_list_cap)?,
        moe_hidden: alloc_bytes(device, m * cfg.n_expert_used * cfg.n_ff_exp * 2)?,
        moe_down_parts: alloc_bytes(device, m * cfg.n_expert_used * n_embd * 2)?,
        taps_out: alloc_f32(device, m * 4 * n_embd)?,
    };

    Ok(Ink2PrefillState {
        psos,
        scratch,
        tile_m,
    })
}

pub(super) fn supports_tiled_prefill(cfg: &super::super::Inkling2ResidentConfig) -> bool {
    cfg.n_expert <= 256 && cfg.n_expert_used <= 16 && cfg.shortconv_l_cache <= 4
}

impl MetalResidentInkling2Session {
    /// Dynamically grows all global attention slots' physical KV/pos caches on demand via
    /// a single `MTLBlitCommandEncoder` (2x doubling clamped to `cfg.max_seq_len`).
    /// Keeps startup VRAM tiny (~0.75 GB) even with a 500K logical context window.
    pub(in super::super) fn ensure_global_kv_capacity(
        &mut self,
        required: usize,
    ) -> Result<(), String> {
        if required > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        let mut current_cap = usize::MAX;
        for s in &self.slots {
            if !s.is_swa && s.capacity < current_cap {
                current_cap = s.capacity;
            }
        }
        if current_cap == usize::MAX || required <= current_cap {
            return Ok(());
        }
        let mut new_cap = current_cap.max(64);
        while new_cap < required {
            new_cap = new_cap.saturating_mul(2);
        }
        new_cap = new_cap.min(self.cfg.max_seq_len).max(required);

        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let new_kv_bytes = new_cap * kv_dim * 2;
        let new_pos_bytes = new_cap * 4;
        let mut replacements: Vec<(usize, MtlBuf, MtlBuf, MtlBuf)> = Vec::new();
        for (idx, s) in self.slots.iter().enumerate() {
            if !s.is_swa && s.capacity < new_cap {
                let k_new = alloc_bytes(&self.device, new_kv_bytes)?;
                let v_new = alloc_bytes(&self.device, new_kv_bytes)?;
                let pos_new = alloc_bytes(&self.device, new_pos_bytes)?;
                fill_u32_buffer(&pos_new, u32::MAX);
                replacements.push((idx, k_new, v_new, pos_new));
            }
        }
        if replacements.is_empty() {
            return Ok(());
        }

        let live_tokens = self.seq_pos;
        if live_tokens > 0 {
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; `blitCommandEncoder` returns an active blit encoder.
            let blit: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
            let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;
            let kv_copy_bytes = live_tokens * kv_dim * 2;
            let pos_copy_bytes = live_tokens * 4;
            // SAFETY: active blit encoder; copy sizes are within both old and new capacities.
            unsafe {
                for (idx, k_new, v_new, pos_new) in &replacements {
                    let old = &self.slots[*idx];
                    let kv_len = kv_copy_bytes.min(old.k_cache.length());
                    let pos_len = pos_copy_bytes.min(old.pos_cache.length());
                    let _: () = msg_send![
                        &*blit,
                        copyFromBuffer: &*old.k_cache,
                        sourceOffset: 0_usize,
                        toBuffer: &**k_new,
                        destinationOffset: 0_usize,
                        size: kv_len
                    ];
                    let _: () = msg_send![
                        &*blit,
                        copyFromBuffer: &*old.v_cache,
                        sourceOffset: 0_usize,
                        toBuffer: &**v_new,
                        destinationOffset: 0_usize,
                        size: kv_len
                    ];
                    let _: () = msg_send![
                        &*blit,
                        copyFromBuffer: &*old.pos_cache,
                        sourceOffset: 0_usize,
                        toBuffer: &**pos_new,
                        destinationOffset: 0_usize,
                        size: pos_len
                    ];
                }
                let _: () = msg_send![&*blit, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        }

        for (idx, k_new, v_new, pos_new) in replacements {
            let s = &mut self.slots[idx];
            s.k_cache = k_new;
            s.v_cache = v_new;
            s.pos_cache = pos_new;
            s.capacity = new_cap;
        }
        if self.profile > 0 {
            eprintln!(
                "[ink2-kv] dynamically grew global KV capacity {current_cap} -> {new_cap} (max_seq_len={})",
                self.cfg.max_seq_len
            );
        }
        Ok(())
    }

    /// Saves a bit-exact GPU checkpoint of all 48 short-conv histories, all SWA KV/pos caches,
    /// and optional DSpark `f_rnn_last` via a single `MTLBlitCommandEncoder`, reusing `dst`'s
    /// GPU buffers across turns with zero repeated allocations.
    pub fn save_prefix_checkpoint(
        &self,
        dst: &mut Option<Inkling2PrefixCheckpoint>,
        drafter: Option<&MetalInkling2DsparkDrafter>,
    ) -> Result<(), String> {
        let dspark_f_rnn = drafter.map(MetalInkling2DsparkDrafter::f_rnn_last_mtl);
        let mut conv_total = 0_usize;
        let mut swa_total = 0_usize;
        for s in &self.slots {
            conv_total += s.k_conv_hist.length()
                + s.v_conv_hist.length()
                + s.attn_post_hist.length()
                + s.ffn_post_hist.length();
            if s.is_swa {
                swa_total += s.k_cache.length() + s.v_cache.length() + s.pos_cache.length();
            }
        }
        let dspark_len = dspark_f_rnn.map(|b| b.length()).unwrap_or(0);
        let needs_alloc = match dst {
            Some(c) => {
                c.conv_pack.length() < conv_total
                    || c.swa_kv_pack.length() < swa_total
                    || c.dspark_f_rnn.as_ref().map(|b| b.length()).unwrap_or(0) != dspark_len
            }
            None => true,
        };
        if needs_alloc {
            let conv_pack = alloc_bytes(&self.device, conv_total.max(4))?;
            let swa_kv_pack = alloc_bytes(&self.device, swa_total.max(4))?;
            let dspark_buf = if dspark_len > 0 {
                Some(alloc_bytes(&self.device, dspark_len)?)
            } else {
                None
            };
            *dst = Some(Inkling2PrefixCheckpoint {
                pos: self.seq_pos,
                conv_pack,
                swa_kv_pack,
                dspark_f_rnn: dspark_buf,
            });
        }
        let ckpt = dst
            .as_mut()
            .ok_or_else(|| "Inkling2 checkpoint allocation missing".to_string())?;

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; `blitCommandEncoder` returns an active blit encoder.
        let blit: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
        let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;

        let mut conv_off = 0_usize;
        let mut swa_off = 0_usize;
        // SAFETY: active blit encoder; source and destination offsets are within allocated lengths.
        unsafe {
            for s in &self.slots {
                for src in [
                    &s.k_conv_hist,
                    &s.v_conv_hist,
                    &s.attn_post_hist,
                    &s.ffn_post_hist,
                ] {
                    let len = src.length();
                    let _: () = msg_send![
                        &*blit,
                        copyFromBuffer: &**src,
                        sourceOffset: 0_usize,
                        toBuffer: &*ckpt.conv_pack,
                        destinationOffset: conv_off,
                        size: len
                    ];
                    conv_off += len;
                }
                if s.is_swa {
                    for src in [&s.k_cache, &s.v_cache, &s.pos_cache] {
                        let len = src.length();
                        let _: () = msg_send![
                            &*blit,
                            copyFromBuffer: &**src,
                            sourceOffset: 0_usize,
                            toBuffer: &*ckpt.swa_kv_pack,
                            destinationOffset: swa_off,
                            size: len
                        ];
                        swa_off += len;
                    }
                }
            }
            if let (Some(src_f), Some(dst_f)) = (dspark_f_rnn, ckpt.dspark_f_rnn.as_ref()) {
                let len = src_f.length();
                let _: () = msg_send![
                    &*blit,
                    copyFromBuffer: &**src_f,
                    sourceOffset: 0_usize,
                    toBuffer: &**dst_f,
                    destinationOffset: 0_usize,
                    size: len
                ];
            }
            let _: () = msg_send![&*blit, endEncoding];
        }

        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        ckpt.pos = self.seq_pos;
        Ok(())
    }

    /// Restores a previously saved `Inkling2PrefixCheckpoint` bit-for-bit via a single
    /// `MTLBlitCommandEncoder`, clears global slots' `pos_cache[cp..old_seq_pos]`,
    /// resets `self.seq_pos = cp` and `drafter.ctx_len = cp`, and returns `cp`.
    pub fn restore_prefix_checkpoint(
        &mut self,
        ckpt: &Inkling2PrefixCheckpoint,
        mut drafter: Option<&mut MetalInkling2DsparkDrafter>,
    ) -> Result<usize, String> {
        let cp = ckpt.pos;
        if cp == 0 {
            self.reset_state();
            if let Some(d) = drafter.as_deref_mut() {
                d.reset_state();
            }
            return Ok(0);
        }
        let dspark_f_rnn = drafter
            .as_deref()
            .map(MetalInkling2DsparkDrafter::f_rnn_last_mtl);
        let old_seq_pos = self.seq_pos;
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; `blitCommandEncoder` returns an active blit encoder.
        let blit: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
        let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;

        let mut conv_off = 0_usize;
        let mut swa_off = 0_usize;
        // SAFETY: active blit encoder; offsets match `save_prefix_checkpoint`.
        unsafe {
            for s in &self.slots {
                for dst in [
                    &s.k_conv_hist,
                    &s.v_conv_hist,
                    &s.attn_post_hist,
                    &s.ffn_post_hist,
                ] {
                    let len = dst.length();
                    let _: () = msg_send![
                        &*blit,
                        copyFromBuffer: &*ckpt.conv_pack,
                        sourceOffset: conv_off,
                        toBuffer: &**dst,
                        destinationOffset: 0_usize,
                        size: len
                    ];
                    conv_off += len;
                }
                if s.is_swa {
                    for dst in [&s.k_cache, &s.v_cache, &s.pos_cache] {
                        let len = dst.length();
                        let _: () = msg_send![
                            &*blit,
                            copyFromBuffer: &*ckpt.swa_kv_pack,
                            sourceOffset: swa_off,
                            toBuffer: &**dst,
                            destinationOffset: 0_usize,
                            size: len
                        ];
                        swa_off += len;
                    }
                }
            }
            if let (Some(dst_f), Some(src_f)) = (dspark_f_rnn, ckpt.dspark_f_rnn.as_ref()) {
                let len = dst_f.length().min(src_f.length());
                let _: () = msg_send![
                    &*blit,
                    copyFromBuffer: &**src_f,
                    sourceOffset: 0_usize,
                    toBuffer: &**dst_f,
                    destinationOffset: 0_usize,
                    size: len
                ];
            }
            let _: () = msg_send![&*blit, endEncoding];
        }

        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

        // Clear global slots' pos_cache entries at or past `cp` so no stale future positions remain.
        if old_seq_pos > cp {
            for s in &self.slots {
                if !s.is_swa {
                    let clear_end = old_seq_pos.min(s.capacity);
                    if cp < clear_end {
                        // SAFETY: `pos_cache` is StorageModeShared with `s.capacity` u32s.
                        unsafe {
                            let ptr = s.pos_cache.contents().as_ptr().cast::<u32>();
                            for idx in cp..clear_end {
                                *ptr.add(idx) = u32::MAX;
                            }
                        }
                    }
                }
            }
        }
        self.seq_pos = cp;
        if let Some(d) = drafter {
            d.set_ctx_len(cp);
        }
        Ok(cp)
    }
}
