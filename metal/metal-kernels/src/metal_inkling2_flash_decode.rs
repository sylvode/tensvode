//! Unified 2-stage GQA-Grouped Split-KV FlashDecoding for `MetalResidentInkling2Session`.
//!
//! Used by both single-token autoregressive decode (`M=1`) and DSpark multi-token verify
//! (`M=1..=8`) on global attention layers once `cache_len >= splitkv_min_len` (default 1024).
//!
//! Stage 1 (`tv_ink2_gqa_splitkv_stage1`):
//! - Groups all query heads sharing one KV head (e.g. 8:1 GQA) into a single 8-SIMD-group
//!   threadgroup and shares a 4 KB `tg_k`/`tg_v` tile across up to `4` verify tokens (`m_cnt <= 4`),
//!   cutting DRAM KV bandwidth by 8x (`M=1`) to 32x (`M=4`).
//! - Splits `[0, cache_len)` across GPU-tier-adaptive `n_splits` (8 on Base, 16 on Pro,
//!   32 on Max/Ultra) so every Apple Silicon core stays saturated from 1K to 500K context.
//!
//! Stage 2 (`tv_ink2_gqa_splitkv_stage2`):
//! - 1 SIMD-group per `(head, token)` performs exact log-sum-exp reduction across `n_splits`
//!   with virtual zero-sink initialization and fused sigmoid output gating.

use core::ffi::c_void;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLDevice};

use crate::metal_gpu_exec::imp::{
    MtlSize, check_command_buffer_status, compile_library, pipeline_from_library,
};
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::imp::{
    GpuInk2Layer, GpuInk2SlotState, MetalResidentInkling2Session, MtlBuf, MtlPso, alloc_f32,
    memory_barrier,
};

/// Maximum number of KV splits supported across M1..M5 Base/Pro/Max/Ultra.
pub(super) const INK2_MAX_SPLITKV_SPLITS: usize = 32;

/// Default minimum `cache_len` before activating 2-stage Split-KV FlashDecoding.
pub(super) const DEFAULT_INK2_SPLITKV_MIN_LEN: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2SplitKvParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    cache_len: u32,
    start_pos: u32,
    window_limit: u32,
    batch_m: u32,
    n_splits: u32,
    part_stride: u32,
    qk_scale: f32,
}

pub(super) struct Ink2SplitKvState {
    stage1: MtlPso,
    stage2: MtlPso,
    partials: MtlBuf,
    tier_splits: usize,
    min_len: usize,
}

/// Chooses GPU-tier-appropriate Split-KV target split count from the Metal device name.
#[must_use]
pub(super) fn tier_splitkv_target(device_name: &str) -> usize {
    let lower = device_name.to_ascii_lowercase();
    if lower.contains("ultra") || lower.contains("max") {
        32
    } else if lower.contains("pro") {
        16
    } else {
        8
    }
}

/// Computes active `n_splits` for `cache_len`, keeping at least 128 KV tokens per split.
#[must_use]
pub(super) fn choose_splitkv_splits(tier_target: usize, cache_len: usize) -> usize {
    let by_len = (cache_len / 128).max(1);
    tier_target.min(by_len).clamp(1, INK2_MAX_SPLITKV_SPLITS)
}

pub(super) fn init_splitkv_state(
    device: &ProtocolObject<dyn MTLDevice>,
    cfg: &super::Inkling2ResidentConfig,
) -> Result<Ink2SplitKvState, String> {
    let msl = crate::metal_shared_msl::compose_msl_with_shared(MSL_INKLING2_FLASH_DECODE_BODY);
    let lib = compile_library(device, &msl)
        .map_err(|e| format!("Inkling2 Split-KV MSL compile failed: {e:?}"))?;
    let stage1 = pipeline_from_library(device, &lib, "tv_ink2_gqa_splitkv_stage1")
        .map_err(|e| format!("Inkling2 Split-KV stage1 PSO failed: {e:?}"))?;
    let stage2 = pipeline_from_library(device, &lib, "tv_ink2_gqa_splitkv_stage2")
        .map_err(|e| format!("Inkling2 Split-KV stage2 PSO failed: {e:?}"))?;

    let part_stride = cfg.head_dim + 4;
    let total_floats = MAX_INK2_VERIFY_BATCH * cfg.n_head * INK2_MAX_SPLITKV_SPLITS * part_stride;
    let partials = alloc_f32(device, total_floats.max(4))?;
    let dev_name = device.name().to_string();
    let tier_splits = tier_splitkv_target(&dev_name);
    let min_len = std::env::var("TV_INKLING2_SPLITKV_MIN")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_INK2_SPLITKV_MIN_LEN);

    Ok(Ink2SplitKvState {
        stage1,
        stage2,
        partials,
        tier_splits,
        min_len,
    })
}

impl MetalResidentInkling2Session {
    /// Overrides the Split-KV activation threshold in tests for A/B parity verification.
    #[cfg(test)]
    pub(super) fn set_splitkv_min_len_for_test(&mut self, min_len: usize) {
        self.splitkv.min_len = min_len;
    }

    /// Returns true if GQA-Grouped Split-KV FlashDecoding should run for this layer & sequence length.
    #[inline]
    pub(super) fn should_use_splitkv(&self, layer: &GpuInk2Layer, cache_len: usize) -> bool {
        !layer.is_swa
            && cache_len >= self.splitkv.min_len
            && self.cfg.head_dim <= 128
            && self.cfg.d_rel <= 32
            && self.cfg.n_head_kv > 0
            && self.cfg.n_head % self.cfg.n_head_kv == 0
    }

    /// Encodes 2-stage GQA-Grouped Split-KV FlashDecoding for `batch_m` (`1..=8`) tokens.
    /// Caller must insert a `memory_barrier(encoder)` after this call before reading `attn_out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_gqa_splitkv(
        &self,
        encoder: &AnyObject,
        layer: &GpuInk2Layer,
        slot: &GpuInk2SlotState,
        q_buf: &MtlBuf,
        r_buf: &MtlBuf,
        sinks: &MtlBuf,
        gate_logits: &MtlBuf,
        attn_out: &MtlBuf,
        cache_len: usize,
        start_pos: usize,
        window_limit: u32,
        batch_m: usize,
    ) {
        let n_splits = choose_splitkv_splits(self.splitkv.tier_splits, cache_len);
        let group_size = self.cfg.n_head / self.cfg.n_head_kv;
        let n_gblk = group_size.div_ceil(8);
        let part_stride = self.cfg.head_dim + 4;
        let params = Ink2SplitKvParams {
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
            start_pos: start_pos as u32,
            window_limit,
            batch_m: batch_m as u32,
            n_splits: n_splits as u32,
            part_stride: part_stride as u32,
            qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
        };

        let tg1 = MtlSize {
            width: self.cfg.n_head_kv * n_gblk,
            height: n_splits,
            depth: batch_m.div_ceil(4),
        };
        let tptg1 = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let tg2 = MtlSize {
            width: self.cfg.n_head,
            height: batch_m,
            depth: 1,
        };
        let tptg2 = MtlSize {
            width: 32,
            height: 1,
            depth: 1,
        };

        // SAFETY: active compute encoder; all buffers remain resident past command completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.splitkv.stage1];
            let _: () = msg_send![encoder, setBuffer: &**q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**r_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**sinks, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.splitkv.partials, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                length: core::mem::size_of::<Ink2SplitKvParams>(),
                atIndex: 8_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg1];
        }
        memory_barrier(encoder);
        // SAFETY: active compute encoder; Stage 1 partials are visible after barrier.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.splitkv.stage2];
            let _: () = msg_send![encoder, setBuffer: &*self.splitkv.partials, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**gate_logits, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**attn_out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                length: core::mem::size_of::<Ink2SplitKvParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg2, threadsPerThreadgroup: tptg2];
        }
    }

    /// Executes one token forward pass through all 48 effective layers + soft-capped LM head
    /// and returns the full FP32 vocabulary logits for stochastic sampling (`temperature > 0`).
    pub fn step_token_logits(&mut self, token_id: u32) -> Result<Vec<f32>, String> {
        if self.seq_pos >= self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + 1)?;
        let vocab = self.cfg.vocab_size_unpadded;
        if self.logits_out.is_none() {
            self.logits_out = Some(alloc_f32(&self.device, vocab)?);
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

        let logits_buf = self
            .logits_out
            .as_ref()
            .ok_or_else(|| "Inkling2 logits buffer uninitialized".to_string())?;
        self.encode_full_step(&encoder, token_id, self.seq_pos, false, Some(logits_buf));
        self.seq_pos += 1;

        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

        let logits_buf = self
            .logits_out
            .as_ref()
            .ok_or_else(|| "Inkling2 logits buffer uninitialized".to_string())?;
        let mut out = vec![0.0_f32; vocab];
        // SAFETY: `logits_buf` is StorageModeShared with at least `vocab` f32 elements and GPU completed.
        unsafe {
            let src = logits_buf.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), vocab);
        }
        Ok(out)
    }

    /// Executes one token forward pass and returns `(logits[vocab_unpadded], epilogue_normed_hidden[n_embd])`.
    /// Reads the already-computed `self.scratch.ffn_normed` shared Metal buffer with zero extra kernels.
    pub fn step_token_logits_and_hidden(
        &mut self,
        token_id: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let logits = self.step_token_logits(token_id)?;
        let n_embd = self.cfg.n_embd;
        let mut hidden = vec![0.0_f32; n_embd];
        // SAFETY: `self.scratch.ffn_normed` is StorageModeShared with >= `n_embd` f32 elements and GPU completed.
        unsafe {
            let src = self.scratch.ffn_normed.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(src, hidden.as_mut_ptr(), n_embd);
        }
        Ok((logits, hidden))
    }

    /// Executes ONLY prelude + Loop-1 (`pass == 0`) on Apple Silicon Metal with zero pass-2/3
    /// loops, zero postlude, and zero 200K LM-head GEMV (`lm_head_gemv_calls == 0`), returning
    /// the normalized Loop-1 hidden state (`n_embd` FP32 values) from unified shared memory.
    pub fn step_token_loop1_hidden_no_lm_head(
        &mut self,
        token_id: u32,
    ) -> Result<Vec<f32>, String> {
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

        self.encode_loop1_hidden_step(&encoder, token_id, self.seq_pos);
        self.seq_pos += 1;

        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

        let n_embd = self.cfg.n_embd;
        let mut hidden = vec![0.0_f32; n_embd];
        // SAFETY: `self.scratch.ffn_normed` is StorageModeShared with >= `n_embd` f32 elements and GPU completed.
        unsafe {
            let src = self.scratch.ffn_normed.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(src, hidden.as_mut_ptr(), n_embd);
        }
        Ok(hidden)
    }
}

const MSL_INKLING2_FLASH_DECODE_BODY: &str = r#"
struct Ink2SplitKvParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint cache_len;
    uint start_pos;
    uint window_limit;
    uint batch_m;
    uint n_splits;
    uint part_stride;
    float qk_scale;
};

// Stage 1: GQA-Grouped Split-KV FlashDecoding (4 KB TG SRAM, 8x-32x less DRAM KV traffic).
// Grid: (n_head_kv * ceil(group_size/8), n_splits, ceil(batch_m/4)), TPTG: (256, 1, 1).
kernel void tv_ink2_gqa_splitkv_stage1(
    device const float* Q [[buffer(0)]],
    device const float* R [[buffer(1)]],
    device const float* Sinks [[buffer(2)]],
    device const float* RelBias [[buffer(3)]],
    device const half* KCache [[buffer(4)]],
    device const half* VCache [[buffer(5)]],
    device const uint* PosCache [[buffer(6)]],
    device float* Partials [[buffer(7)]],
    constant Ink2SplitKvParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint group_size = p.n_head / p.n_head_kv;
    uint n_gblk = (group_size + 7u) >> 3u;
    uint kh = tgid.x / n_gblk;
    uint g_in_grp = (tgid.x % n_gblk) * 8u + sg;
    uint sp = tgid.y;
    uint m_base = tgid.z * 4u;
    if (kh >= p.n_head_kv || sp >= p.n_splits || m_base >= p.batch_m) { return; }

    uint m_cnt = min(4u, p.batch_m - m_base);
    bool sg_active = (g_in_grp < group_size);
    uint h = kh * group_size + (sg_active ? g_in_grp : 0u);

    uint chunk = (p.cache_len + p.n_splits - 1u) / p.n_splits;
    uint kv_start = sp * chunk;
    uint kv_end = min(kv_start + chunk, p.cache_len);

    if (kv_start >= kv_end) {
        if (sg_active && lane == 0u) {
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                ulong p_base = (ulong((m_base + mi) * p.n_head + h) * ulong(p.n_splits) + ulong(sp)) * ulong(p.part_stride);
                Partials[p_base + ulong(p.head_dim)] = -INFINITY;
                Partials[p_base + ulong(p.head_dim + 1u)] = 0.0f;
            }
        }
        return;
    }

    threadgroup half tg_k[8 * 128];
    threadgroup half tg_v[8 * 128];
    threadgroup uint tg_kpos[8];

    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint r_dim = p.n_head * p.d_rel;
    uint d4 = lane * 4u;
    bool full4 = (d4 + 4u <= p.head_dim);

    if (m_cnt == 1u) {
        // Specialized M=1 autoregressive decode path (minimal register pressure, max occupancy).
        uint pos0 = p.start_pos + m_base;
        float4 q4 = float4(0.0f);
        float r_val = 0.0f;
        float sink_h = 0.0f;
        if (sg_active) {
            ulong qb = ulong(m_base) * ulong(q_dim) + ulong(h * p.head_dim);
            if (full4) {
                q4 = *reinterpret_cast<device const float4*>(Q + qb + ulong(d4));
            } else {
                if (d4 < p.head_dim)      { q4.x = Q[qb + d4]; }
                if (d4 + 1u < p.head_dim) { q4.y = Q[qb + d4 + 1u]; }
                if (d4 + 2u < p.head_dim) { q4.z = Q[qb + d4 + 2u]; }
                if (d4 + 3u < p.head_dim) { q4.w = Q[qb + d4 + 3u]; }
            }
            if (lane < p.d_rel) {
                r_val = R[ulong(m_base) * ulong(r_dim) + ulong(h * p.d_rel + lane)];
            }
            sink_h = Sinks[ulong(m_base) * ulong(p.n_head) + ulong(h)];
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float4 acc4 = float4(0.0f);

        for (uint kv_base = kv_start; kv_base < kv_end; kv_base += 8u) {
            uint idx = kv_base + sg;
            bool idx_ok = (idx < kv_end);
            uint kp_load = idx_ok ? PosCache[idx] : 0xFFFFFFFFu;
            if (lane == 0u) { tg_kpos[sg] = kp_load; }
            bool slot_ok = idx_ok && (kp_load <= pos0) && ((pos0 - kp_load) < p.window_limit);
            if (slot_ok) {
                ulong kv_off = ulong(idx) * ulong(kv_dim) + ulong(kh * p.head_dim);
                if (full4) {
                    *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 128u + d4]) =
                        *reinterpret_cast<device const half4*>(KCache + kv_off + ulong(d4));
                    *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 128u + d4]) =
                        *reinterpret_cast<device const half4*>(VCache + kv_off + ulong(d4));
                } else {
                    half4 kh4 = half4(0.0h), vh4 = half4(0.0h);
                    if (d4 < p.head_dim)      { kh4.x = KCache[kv_off + d4];      vh4.x = VCache[kv_off + d4]; }
                    if (d4 + 1u < p.head_dim) { kh4.y = KCache[kv_off + d4 + 1u]; vh4.y = VCache[kv_off + d4 + 1u]; }
                    if (d4 + 2u < p.head_dim) { kh4.z = KCache[kv_off + d4 + 2u]; vh4.z = VCache[kv_off + d4 + 2u]; }
                    if (d4 + 3u < p.head_dim) { kh4.w = KCache[kv_off + d4 + 3u]; vh4.w = VCache[kv_off + d4 + 3u]; }
                    *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 128u + d4]) = kh4;
                    *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 128u + d4]) = vh4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                uint t_cnt = min(8u, kv_end - kv_base);
                for (uint t = 0u; t < t_cnt; ++t) {
                    uint k_pos = tg_kpos[t];
                    if (k_pos > pos0) { continue; }
                    uint dist = pos0 - k_pos;
                    if (dist >= p.window_limit) { continue; }
                    float4 k4 = float4(*reinterpret_cast<threadgroup const half4*>(&tg_k[t * 128u + d4]));
                    float4 prod = q4 * k4;
                    float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

                    float rel_b = 0.0f;
                    if (dist < p.rel_extent) {
                        float rb = (lane < p.d_rel) ? RelBias[ulong(dist) * ulong(p.d_rel) + lane] : 0.0f;
                        rel_b = simd_sum(r_val * rb);
                    }

                    float s = dot * p.qk_scale + rel_b - sink_h;
                    float m_new = max(m_max, s);
                    float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                    float w = exp(s - m_new);
                    l_sum = l_sum * alpha + w;
                    m_max = m_new;

                    float4 v4 = float4(*reinterpret_cast<threadgroup const half4*>(&tg_v[t * 128u + d4]));
                    acc4 = fma(float4(w), v4, acc4 * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            ulong p_base = (ulong(m_base * p.n_head + h) * ulong(p.n_splits) + ulong(sp)) * ulong(p.part_stride);
            if (full4) {
                *reinterpret_cast<device float4*>(Partials + p_base + ulong(d4)) = acc4;
            } else {
                if (d4 < p.head_dim)      { Partials[p_base + d4]      = acc4.x; }
                if (d4 + 1u < p.head_dim) { Partials[p_base + d4 + 1u] = acc4.y; }
                if (d4 + 2u < p.head_dim) { Partials[p_base + d4 + 2u] = acc4.z; }
                if (d4 + 3u < p.head_dim) { Partials[p_base + d4 + 3u] = acc4.w; }
            }
            if (lane == 0u) {
                Partials[p_base + ulong(p.head_dim)] = m_max;
                Partials[p_base + ulong(p.head_dim + 1u)] = l_sum;
            }
        }
    } else {
        // Multi-token verify path (m_cnt = 2..4): shares K/V DRAM reads across BOTH GQA group AND m_cnt tokens!
        uint pos_min = p.start_pos + m_base;
        uint pos_max = p.start_pos + m_base + m_cnt - 1u;
        float4 q4[4];
        float r_val[4];
        float sink_h[4];
        float m_max[4];
        float l_sum[4];
        float4 acc4[4];
        for (uint mi = 0u; mi < 4u; ++mi) {
            q4[mi] = float4(0.0f);
            r_val[mi] = 0.0f;
            sink_h[mi] = 0.0f;
            m_max[mi] = -INFINITY;
            l_sum[mi] = 0.0f;
            acc4[mi] = float4(0.0f);
            if (sg_active && mi < m_cnt) {
                uint m = m_base + mi;
                ulong qb = ulong(m) * ulong(q_dim) + ulong(h * p.head_dim);
                if (full4) {
                    q4[mi] = *reinterpret_cast<device const float4*>(Q + qb + ulong(d4));
                } else {
                    if (d4 < p.head_dim)      { q4[mi].x = Q[qb + d4]; }
                    if (d4 + 1u < p.head_dim) { q4[mi].y = Q[qb + d4 + 1u]; }
                    if (d4 + 2u < p.head_dim) { q4[mi].z = Q[qb + d4 + 2u]; }
                    if (d4 + 3u < p.head_dim) { q4[mi].w = Q[qb + d4 + 3u]; }
                }
                if (lane < p.d_rel) {
                    r_val[mi] = R[ulong(m) * ulong(r_dim) + ulong(h * p.d_rel + lane)];
                }
                sink_h[mi] = Sinks[ulong(m) * ulong(p.n_head) + ulong(h)];
            }
        }

        for (uint kv_base = kv_start; kv_base < kv_end; kv_base += 8u) {
            uint idx = kv_base + sg;
            bool idx_ok = (idx < kv_end);
            uint kp_load = idx_ok ? PosCache[idx] : 0xFFFFFFFFu;
            if (lane == 0u) { tg_kpos[sg] = kp_load; }
            bool slot_ok = idx_ok && (kp_load <= pos_max)
                && (pos_min <= kp_load || (pos_min - kp_load) < p.window_limit);
            if (slot_ok) {
                ulong kv_off = ulong(idx) * ulong(kv_dim) + ulong(kh * p.head_dim);
                if (full4) {
                    *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 128u + d4]) =
                        *reinterpret_cast<device const half4*>(KCache + kv_off + ulong(d4));
                    *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 128u + d4]) =
                        *reinterpret_cast<device const half4*>(VCache + kv_off + ulong(d4));
                } else {
                    half4 kh4 = half4(0.0h), vh4 = half4(0.0h);
                    if (d4 < p.head_dim)      { kh4.x = KCache[kv_off + d4];      vh4.x = VCache[kv_off + d4]; }
                    if (d4 + 1u < p.head_dim) { kh4.y = KCache[kv_off + d4 + 1u]; vh4.y = VCache[kv_off + d4 + 1u]; }
                    if (d4 + 2u < p.head_dim) { kh4.z = KCache[kv_off + d4 + 2u]; vh4.z = VCache[kv_off + d4 + 2u]; }
                    if (d4 + 3u < p.head_dim) { kh4.w = KCache[kv_off + d4 + 3u]; vh4.w = VCache[kv_off + d4 + 3u]; }
                    *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 128u + d4]) = kh4;
                    *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 128u + d4]) = vh4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                uint t_cnt = min(8u, kv_end - kv_base);
                for (uint t = 0u; t < t_cnt; ++t) {
                    uint k_pos = tg_kpos[t];
                    if (k_pos > pos_max) { continue; }
                    if (pos_min > k_pos && (pos_min - k_pos) >= p.window_limit) { continue; }
                    float4 k4 = float4(*reinterpret_cast<threadgroup const half4*>(&tg_k[t * 128u + d4]));
                    float4 v4 = float4(*reinterpret_cast<threadgroup const half4*>(&tg_v[t * 128u + d4]));
                    for (uint mi = 0u; mi < m_cnt; ++mi) {
                        uint pos_m = pos_min + mi;
                        if (k_pos > pos_m) { continue; }
                        uint dist = pos_m - k_pos;
                        if (dist >= p.window_limit) { continue; }
                        float4 prod = q4[mi] * k4;
                        float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                        float rel_b = 0.0f;
                        if (dist < p.rel_extent) {
                            float rb = (lane < p.d_rel) ? RelBias[ulong(dist) * ulong(p.d_rel) + lane] : 0.0f;
                            rel_b = simd_sum(r_val[mi] * rb);
                        }
                        float s = dot * p.qk_scale + rel_b - sink_h[mi];
                        float m_new = max(m_max[mi], s);
                        float alpha = (l_sum[mi] > 0.0f) ? exp(m_max[mi] - m_new) : 0.0f;
                        float w = exp(s - m_new);
                        l_sum[mi] = l_sum[mi] * alpha + w;
                        m_max[mi] = m_new;
                        acc4[mi] = fma(float4(w), v4, acc4[mi] * alpha);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                ulong p_base = (ulong((m_base + mi) * p.n_head + h) * ulong(p.n_splits) + ulong(sp)) * ulong(p.part_stride);
                if (full4) {
                    *reinterpret_cast<device float4*>(Partials + p_base + ulong(d4)) = acc4[mi];
                } else {
                    if (d4 < p.head_dim)      { Partials[p_base + d4]      = acc4[mi].x; }
                    if (d4 + 1u < p.head_dim) { Partials[p_base + d4 + 1u] = acc4[mi].y; }
                    if (d4 + 2u < p.head_dim) { Partials[p_base + d4 + 2u] = acc4[mi].z; }
                    if (d4 + 3u < p.head_dim) { Partials[p_base + d4 + 3u] = acc4[mi].w; }
                }
                if (lane == 0u) {
                    Partials[p_base + ulong(p.head_dim)] = m_max[mi];
                    Partials[p_base + ulong(p.head_dim + 1u)] = l_sum[mi];
                }
            }
        }
    }
}

// Stage 2: Exact log-sum-exp combine across n_splits + virtual zero sink + fused sigmoid gate.
// Grid: (n_head, batch_m, 1), TPTG: (32, 1, 1) — zero TG SRAM, zero barriers!
kernel void tv_ink2_gqa_splitkv_stage2(
    device const float* Partials [[buffer(0)]],
    device const float* GateLogits [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2SplitKvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_head || m >= p.batch_m) { return; }
    uint lane = tptg.x;
    uint d4 = lane * 4u;
    bool full4 = (d4 + 4u <= p.head_dim);

    // Virtual zero sink: score = 0.0f, value = 0.0f => (m_tot = 0.0f, l_tot = 1.0f, acc = 0.0f).
    float m_tot = 0.0f;
    float l_tot = 1.0f;
    float4 acc4 = float4(0.0f);

    ulong head_base = ulong(m * p.n_head + h) * ulong(p.n_splits);
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        ulong p_base = (head_base + ulong(sp)) * ulong(p.part_stride);
        float sm = Partials[p_base + ulong(p.head_dim)];
        float sl = Partials[p_base + ulong(p.head_dim + 1u)];
        if (sl > 0.0f) {
            float m_new = max(m_tot, sm);
            float a_old = exp(m_tot - m_new);
            float a_sp = exp(sm - m_new);
            float4 sv4 = float4(0.0f);
            if (full4) {
                sv4 = *reinterpret_cast<device const float4*>(Partials + p_base + ulong(d4));
            } else {
                if (d4 < p.head_dim)      { sv4.x = Partials[p_base + d4]; }
                if (d4 + 1u < p.head_dim) { sv4.y = Partials[p_base + d4 + 1u]; }
                if (d4 + 2u < p.head_dim) { sv4.z = Partials[p_base + d4 + 2u]; }
                if (d4 + 3u < p.head_dim) { sv4.w = Partials[p_base + d4 + 3u]; }
            }
            acc4 = acc4 * a_old + sv4 * a_sp;
            l_tot = l_tot * a_old + sl * a_sp;
            m_tot = m_new;
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ulong out_base = ulong(m) * ulong(p.n_head * p.head_dim) + ulong(h * p.head_dim);
    if (full4) {
        float4 g4 = *reinterpret_cast<device const float4*>(GateLogits + out_base + ulong(d4));
        float4 o4 = acc4 * inv_l;
        o4.x *= tv_sigmoid(g4.x);
        o4.y *= tv_sigmoid(g4.y);
        o4.z *= tv_sigmoid(g4.z);
        o4.w *= tv_sigmoid(g4.w);
        *reinterpret_cast<device float4*>(Out + out_base + ulong(d4)) = o4;
    } else {
        if (d4 < p.head_dim)      { Out[out_base + d4]      = (acc4.x * inv_l) * tv_sigmoid(GateLogits[out_base + d4]); }
        if (d4 + 1u < p.head_dim) { Out[out_base + d4 + 1u] = (acc4.y * inv_l) * tv_sigmoid(GateLogits[out_base + d4 + 1u]); }
        if (d4 + 2u < p.head_dim) { Out[out_base + d4 + 2u] = (acc4.z * inv_l) * tv_sigmoid(GateLogits[out_base + d4 + 2u]); }
        if (d4 + 3u < p.head_dim) { Out[out_base + d4 + 3u] = (acc4.w * inv_l) * tv_sigmoid(GateLogits[out_base + d4 + 3u]); }
    }
}
"#;
