//! Real multi-slot shared-weight batched decode orchestration for `Qwen4ExpGgufEngine`
//! (`Audit Work Package E` / `T09`).
//!
//! Runs `1..=4` concurrent requests through `MetalResidentQwen4Session::step_multi_slot_decode_argmax`,
//! sharing one full 40-layer weight read per step across all active requests while preserving
//! per-slot isolated GPU KV caches, DeltaNet states, Conv1d histories, and PLE n-gram histories.

use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;

use crate::qwen4_resident_wire::{ResidentQwen4MetalDriver, ResidentRunContext};

/// Computes the longest common prefix length strictly within the prefill slices (`len - 1`)
/// across a concurrent batch of prompts so Paged KV + GDN recurrent state can be snapshotted
/// once at the shared boundary and blitted to all sibling slots in `< 1 ms`.
#[must_use]
pub fn compute_batch_shared_prefix_len(prompt_id_lists: &[Vec<TokenId>]) -> usize {
    if prompt_id_lists.len() < 2 {
        return 0;
    }
    let min_prefill = prompt_id_lists
        .iter()
        .map(|p| p.len().saturating_sub(1))
        .min()
        .unwrap_or(0);
    let first = &prompt_id_lists[0];
    let mut lcp = 0_usize;
    while lcp < min_prefill {
        let tok = first[lcp];
        if prompt_id_lists[1..].iter().all(|p| p[lcp] == tok) {
            lcp += 1;
        } else {
            break;
        }
    }
    lcp
}

/// Per-request output produced by `Qwen4ExpGgufEngine::generate_concurrent_batch_greedy`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4SlotOutput {
    pub request_idx: usize,
    pub prompt_tokens: usize,
    pub restored_prefix_tokens: usize,
    pub text: String,
    pub generated_tokens: Vec<TokenId>,
    pub cancelled: bool,
    pub finish_reason: &'static str,
    pub decode_ms: f64,
}

/// Telemetry & outputs from a true cross-request shared-weight batched decode run (`T09`, `P2`).
#[derive(Clone, Debug)]
pub struct Qwen4MultiSlotBatchReport {
    pub outputs: Vec<Qwen4SlotOutput>,
    pub total_batch_forwards: usize,
    pub multi_request_batch_forwards: usize,
    pub weight_reads_saved: usize,
    pub total_restored_prefix_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub aggregate_tok_s: f64,
    pub executed_on_metal_gpu: bool,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) fn run_qwen4_multislot_batch_metal_per_slot(
    driver: &ResidentQwen4MetalDriver,
    ctx: &ResidentRunContext<'_>,
    prompt_id_lists: &[Vec<TokenId>],
    per_slot_max_tokens: &[usize],
    cancel_slot_at_step: Option<(usize, usize)>,
) -> CoreResult<Qwen4MultiSlotBatchReport> {
    use tensvode_metal_core::Qwen4GpuSlotState;

    if prompt_id_lists.is_empty() || prompt_id_lists.len() > 4 {
        return Err(CoreError::Config(
            "Qwen4 multi-slot Metal batch supports 1..=4 concurrent requests",
        ));
    }
    if per_slot_max_tokens.len() != prompt_id_lists.len() {
        return Err(CoreError::Config(
            "per_slot_max_tokens length must match prompt_id_lists length",
        ));
    }
    let eos = ctx.tokenizer.eos_token();

    let mut st = driver.lock_state()?;

    struct LiveGpuSlot {
        request_idx: usize,
        prompt_tokens: usize,
        restored_prefix_tokens: usize,
        max_new: usize,
        gpu_slot: Qwen4GpuSlotState,
        prev_tokens: Vec<u32>,
        cur_tok: TokenId,
        generated: Vec<TokenId>,
        finished: bool,
        cancelled: bool,
        finish_reason: &'static str,
        decode_ms: f64,
    }

    let t_prefill = Instant::now();
    let shared_lcp = compute_batch_shared_prefix_len(prompt_id_lists);
    let extra_boundary = (shared_lcp >= 16).then_some(shared_lcp);
    let mut total_restored_prefix_tokens = 0_usize;

    let mut live_slots: Vec<LiveGpuSlot> = Vec::with_capacity(prompt_id_lists.len());
    for (idx, prompt_ids) in prompt_id_lists.iter().enumerate() {
        let Some(&last_prompt) = prompt_ids.last() else {
            return Err(CoreError::Config("prompt_ids must not be empty"));
        };
        let slot_max = per_slot_max_tokens[idx].max(1);
        let mut gpu_slot = st
            .session
            .alloc_gpu_slot((idx + 1) as u64)
            .map_err(|e| CoreError::IoError(format!("alloc_gpu_slot: {e}")))?;

        // Reuse shared Paged KV + GDN recurrent state snapshots across concurrent requests
        // and execute Metal 4 NAX chunk-16 batched prefill only for the uncached suffix (`P2`).
        let multislot_opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::default();
        let (prefill_len, restored_prefix) =
            crate::qwen4_agent_cache::metal_hooks::prefill_with_prefix_cache_and_boundary(
                &mut st,
                ctx,
                prompt_ids,
                extra_boundary,
                &multislot_opts,
            )?;
        total_restored_prefix_tokens = total_restored_prefix_tokens.saturating_add(restored_prefix);

        st.session
            .save_active_to_slot(&mut gpu_slot, prefill_len)
            .map_err(|e| CoreError::IoError(format!("save_active_to_slot: {e}")))?;
        let slot_prev_tokens = st.prev_tokens.clone();
        live_slots.push(LiveGpuSlot {
            request_idx: idx,
            prompt_tokens: prompt_ids.len(),
            restored_prefix_tokens: restored_prefix,
            max_new: slot_max,
            gpu_slot,
            prev_tokens: slot_prev_tokens,
            cur_tok: last_prompt,
            generated: Vec::with_capacity(slot_max),
            finished: false,
            cancelled: false,
            finish_reason: "Length",
            decode_ms: 0.0,
        });
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_decode = Instant::now();
    let mut decode_step = 0_usize;
    let mut total_batch_forwards = 0_usize;
    let mut multi_request_batch_forwards = 0_usize;
    let mut weight_reads_saved = 0_usize;
    let mut total_emitted_tokens = 0_usize;

    loop {
        if let Some((target_idx, at_step)) = cancel_slot_at_step {
            if decode_step == at_step {
                if let Some(s) = live_slots.get_mut(target_idx) {
                    if !s.finished && !s.cancelled {
                        s.cancelled = true;
                        s.finished = true;
                        s.finish_reason = "Cancelled";
                        s.decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
                        s.gpu_slot.zeroize_all();
                    }
                }
            }
        }

        let active_indices: Vec<usize> = live_slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (!s.finished && !s.cancelled).then_some(i))
            .collect();
        if active_indices.is_empty() {
            break;
        }

        let m = active_indices.len();
        let mut embs_owned: Vec<Vec<f32>> = Vec::with_capacity(m);
        let mut ples_owned: Vec<Option<Vec<f32>>> = Vec::with_capacity(m);

        for &idx in &active_indices {
            let cur_tok = live_slots[idx].cur_tok;
            // Temporarily swap this slot's exact PLE n-gram history into `st.prev_tokens`.
            std::mem::swap(&mut st.prev_tokens, &mut live_slots[idx].prev_tokens);
            let has_ple =
                crate::qwen4_resident_wire::prepare_step_inputs_into(&mut st, ctx, cur_tok)?;
            std::mem::swap(&mut st.prev_tokens, &mut live_slots[idx].prev_tokens);
            embs_owned.push(st.emb_scratch.clone());
            ples_owned.push(has_ple.then(|| st.ple_scratch.clone()));
        }

        let emb_refs: Vec<&[f32]> = embs_owned.iter().map(Vec::as_slice).collect();
        let ple_refs: Vec<Option<&[f32]>> = ples_owned.iter().map(|p| p.as_deref()).collect();

        // Collect disjoint mutable references to active GPU slots for one shared-weight forward.
        let mut slot_refs: Vec<&mut Qwen4GpuSlotState> = Vec::with_capacity(m);
        for (i, s) in live_slots.iter_mut().enumerate() {
            if active_indices.contains(&i) {
                slot_refs.push(&mut s.gpu_slot);
            }
        }

        let next_raw = st
            .session
            .step_multi_slot_decode_argmax(&mut slot_refs, &emb_refs, &ple_refs)
            .map_err(|e| CoreError::IoError(format!("step_multi_slot_decode_argmax: {e}")))?;

        total_batch_forwards += 1;
        if m >= 2 {
            multi_request_batch_forwards += 1;
            weight_reads_saved += m - 1;
        }

        let step_elapsed_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        for (&idx, &tok_u32) in active_indices.iter().zip(next_raw.iter()) {
            let tok = TokenId(tok_u32);
            let slot = &mut live_slots[idx];
            if tok == eos {
                slot.finished = true;
                slot.finish_reason = "Eos";
                slot.decode_ms = step_elapsed_ms;
                slot.gpu_slot.zeroize_all();
            } else {
                slot.generated.push(tok);
                total_emitted_tokens += 1;
                slot.cur_tok = tok;
                if slot.generated.len() >= slot.max_new {
                    slot.finished = true;
                    slot.finish_reason = "Length";
                    slot.decode_ms = step_elapsed_ms;
                    slot.gpu_slot.zeroize_all();
                }
            }
        }
        decode_step += 1;
    }

    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_ms = decode_secs * 1000.0;
    let aggregate_tok_s = if total_emitted_tokens > 0 && decode_secs > 0.0 {
        (total_emitted_tokens as f64) / decode_secs
    } else {
        0.0
    };

    let mut outputs = Vec::with_capacity(live_slots.len());
    for s in live_slots {
        let text = ctx.tokenizer.decode_batch_lossy(&s.generated)?;
        let slot_ms = if s.decode_ms > 0.0 {
            s.decode_ms
        } else {
            decode_ms
        };
        outputs.push(Qwen4SlotOutput {
            request_idx: s.request_idx,
            prompt_tokens: s.prompt_tokens,
            restored_prefix_tokens: s.restored_prefix_tokens,
            text,
            generated_tokens: s.generated,
            cancelled: s.cancelled,
            finish_reason: s.finish_reason,
            decode_ms: slot_ms,
        });
    }

    Ok(Qwen4MultiSlotBatchReport {
        outputs,
        total_batch_forwards,
        multi_request_batch_forwards,
        weight_reads_saved,
        total_restored_prefix_tokens,
        prefill_ms,
        decode_ms,
        aggregate_tok_s,
        executed_on_metal_gpu: true,
    })
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) fn run_qwen4_multislot_batch_metal_per_slot(
    _driver: &ResidentQwen4MetalDriver,
    _ctx: &ResidentRunContext<'_>,
    _prompt_id_lists: &[Vec<TokenId>],
    _per_slot_max_tokens: &[usize],
    _cancel_slot_at_step: Option<(usize, usize)>,
) -> CoreResult<Qwen4MultiSlotBatchReport> {
    let _ = Instant::now();
    Err(CoreError::Unsupported(
        "Qwen4 multi-slot Metal batch requires macOS with feature = \"metal\"",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_len_finds_exact_lcp_across_concurrent_prompts() {
        let p0: Vec<TokenId> = [1, 2, 3, 4, 5, 6, 10, 11]
            .into_iter()
            .map(TokenId)
            .collect();
        let p1: Vec<TokenId> = [1, 2, 3, 4, 5, 6, 20, 21, 22]
            .into_iter()
            .map(TokenId)
            .collect();
        let p2: Vec<TokenId> = [1, 2, 3, 4, 5, 6, 30].into_iter().map(TokenId).collect();
        assert_eq!(compute_batch_shared_prefix_len(&[p0, p1, p2]), 6);
        assert_eq!(compute_batch_shared_prefix_len(&[]), 0);
    }
}
