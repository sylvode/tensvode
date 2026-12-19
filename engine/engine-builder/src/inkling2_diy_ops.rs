//! DIY operations for `Inkling2GgufEngine`:
//! - Real stateful 3-pass joint router profiling across all 24 physical layers (`loop_core 6..18`
//!   tracked per pass and jointly aggregated)
//! - Logical expert keep-masking (`exp_probs_b` `-1e9` masking, bit-for-bit equivalent to
//!   physical MoE pruning) with strict `>= expert_used_count` (`>= 8`) hard guard
//! - Explicit varloop depth override (`passes = 2 / 3 / 4`) for DIY experimentation while
//!   preserving strict `FixedDepth` enforcement on default `open_with_loop_passes`
//! - Exact KV/SConv checkpointing and O(1) rollback for full-duplex real-time sessions

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::TokenId;

use super::*;

/// One observed MoE slot routing dispatch for a single token step on `Inkling2GgufEngine`.
#[derive(Clone, Debug)]
pub struct Inkling2SlotRouterTrace {
    pub slot: usize,
    pub physical_layer: usize,
    pub pass: usize,
    pub expert_ids: Vec<u32>,
    pub expert_weights: Vec<f32>,
}

/// Snapshot of an `Inkling2GgufEngine` session state (GPU prefix checkpoint or CPU slots)
/// enabling exact O(1) barge-in truncate/rollback during full-duplex streaming.
pub struct Inkling2DiyCheckpoint {
    pub pos: usize,
    pub(crate) cpu_slots: Option<Vec<SlotKvConvState>>,
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    pub(crate) gpu_ckpt: Option<tensvode_metal_core::Inkling2PrefixCheckpoint>,
}

/// Parses per-layer `new_to_old` retained expert lists from a `tv-component-selection/v1`
/// JSON file (`selection.json` or `surgery_map.json`).
pub fn parse_expert_mask_selection_file(path: &Path) -> CoreResult<BTreeMap<usize, Vec<usize>>> {
    let raw = fs::read_to_string(path).map_err(|e| {
        CoreError::IoError(format!(
            "read Inkling2 expert mask selection `{}`: {e}",
            path.display()
        ))
    })?;
    let doc = parse_json_doc(&raw)?;
    let layers_tbl = doc
        .get("layers")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::Config(
            "expert mask selection JSON missing `layers` object",
        ))?;
    let mut map = BTreeMap::new();
    for (k, v) in layers_tbl {
        let layer_idx = k.parse::<usize>().map_err(|_| {
            CoreError::Config("invalid layer index key in expert mask selection JSON")
        })?;
        let arr = v
            .get("new_to_old")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config(
                "expert mask layer entry missing `new_to_old` array",
            ))?;
        let mut keep = Vec::with_capacity(arr.len());
        for item in arr {
            let eid = item.as_usize().ok_or(CoreError::Config(
                "invalid expert id inside `new_to_old` array",
            ))?;
            keep.push(eid);
        }
        keep.sort_unstable();
        keep.dedup();
        map.insert(layer_idx, keep);
    }
    if map.is_empty() {
        return Err(CoreError::Config(
            "expert mask selection JSON contains zero layers",
        ));
    }
    Ok(map)
}

impl Inkling2GgufEngine {
    /// Opens an `inkling2_loop` GGUF with an explicit DIY variable loop-pass override
    /// (`passes = 1..=5`) even when checkpoint metadata declares `loop.varying = false`.
    ///
    /// Default [`Self::open_with_loop_passes`] remains strictly fail-closed on fixed-depth
    /// checkpoints (`F04` / `C04`).
    pub fn open_with_loop_passes_override(
        path: &Path,
        requested_passes: Option<usize>,
        allow_varloop_override: bool,
    ) -> CoreResult<Self> {
        let mut engine =
            Self::open_with_loop_passes_inner(path, requested_passes, allow_varloop_override)?;
        if let Ok(mask_path) = std::env::var("TV_INKLING2_EXPERT_MASK") {
            let trimmed = mask_path.trim();
            if !trimmed.is_empty() {
                let map = parse_expert_mask_selection_file(Path::new(trimmed))?;
                engine.apply_expert_keep_mask(&map)?;
            }
        }
        if let Ok(lora_path) = std::env::var("TV_INKLING2_LORA") {
            let trimmed = lora_path.trim();
            if !trimmed.is_empty() {
                engine.lm_head_lora = Some(Inkling2LmHeadLora::load_file(Path::new(trimmed))?);
            }
        }
        Ok(engine)
    }

    /// Applies a logical per-layer expert keep mask (`layer_idx -> retained old expert IDs`)
    /// with strict hard-boundary validation (`surviving >= expert_used_count`, i.e., `>= 8`).
    ///
    /// Masks pruned experts in `exp_probs_b` with `-1e9` so they can never enter Top-K
    /// selection while keeping unbiased sigmoid weights of surviving experts bit-identical to
    /// physically pruned GGUFs.
    pub fn apply_expert_keep_mask(
        &mut self,
        layer_keep_masks: &BTreeMap<usize, Vec<usize>>,
    ) -> CoreResult<()> {
        let n_exp = self.meta.expert_count;
        let top_k = self.meta.expert_used_count;
        for (&ip, keep) in layer_keep_masks {
            if ip >= self.meta.block_count {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "inkling2.expert_mask",
                    format!("layer {ip} exceeds block_count {}", self.meta.block_count),
                ));
            }
            if keep.len() < top_k {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "inkling2.expert_mask",
                    format!(
                        "layer {ip} surviving experts {} < num_experts_per_tok {top_k}",
                        keep.len()
                    ),
                ));
            }
            for &eid in keep {
                if eid >= n_exp {
                    return Err(CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "inkling2.expert_mask",
                        format!("layer {ip} expert_id {eid} >= expert_count {n_exp}"),
                    ));
                }
            }
        }

        if let Some(ref gpu) = self.resident_gpu {
            gpu.apply_expert_keep_mask(layer_keep_masks)?;
        }

        for (&ip, keep) in layer_keep_masks {
            if let Some(layer) = self.layers.get_mut(ip) {
                let mut allowed = vec![false; n_exp];
                for &eid in keep {
                    allowed[eid] = true;
                }
                let mut bias = layer
                    .exp_probs_b
                    .clone()
                    .unwrap_or_else(|| vec![0.0_f32; n_exp]);
                for (e, slot) in bias.iter_mut().enumerate() {
                    if !allowed[e] {
                        *slot = -1.0e9_f32;
                    }
                }
                layer.exp_probs_b = Some(bias);
            }
        }
        Ok(())
    }

    /// Runs a real stateful forward pass over `tokens` and records observed Top-K MoE routing
    /// choices across every effective execution slot (all 24 physical layers, with `loop_core`
    /// passes `0..loop_count` tracked separately and ready for 3-pass joint aggregation).
    pub fn profile_tokens_3pass(
        &self,
        tokens: &[TokenId],
    ) -> CoreResult<Vec<Vec<Inkling2SlotRouterTrace>>> {
        if tokens.is_empty() {
            return Err(CoreError::Config(
                "profile_tokens_3pass requires non-empty tokens",
            ));
        }
        if let Some(ref gpu) = self.resident_gpu {
            let _lease = gpu.acquire_session_lease()?;
            gpu.reset_state()?;
            let mut all_tok_traces = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                let traces = gpu.step_token_router_trace(tok.0)?;
                all_tok_traces.push(traces);
            }
            gpu.reset_state()?;
            return Ok(all_tok_traces);
        }

        let mut session = self.start_chat_session();
        let mut all_tok_traces = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let traces = self.forward_token_with_router_trace(
                tok.0,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
            )?;
            session.pos += 1;
            all_tok_traces.push(traces);
        }
        Ok(all_tok_traces)
    }

    fn forward_token_with_router_trace(
        &self,
        token_id: u32,
        pos: usize,
        slots: &mut [SlotKvConvState],
        emb_scratch: &mut Vec<u8>,
    ) -> CoreResult<Vec<Inkling2SlotRouterTrace>> {
        if self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 host router trace unavailable without host layers",
            ));
        }
        let mut cur = self.read_token_embedding(token_id, emb_scratch)?;
        let n_embd = self.meta.embedding_length;
        let start = self.meta.loop_start;
        let end = self.meta.loop_end;
        let n_phys = self.meta.block_count;
        let tau = 1.0_f32
            + self.meta.log_scale_alpha
                * (((pos + 1) as f32) / (self.meta.log_scale_floor as f32))
                    .max(1.0_f32)
                    .ln();
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();
        let mut traces = Vec::with_capacity(self.effective_layer_count());

        for (ip, slot_st) in slots.iter_mut().enumerate().take(start) {
            let (next_cur, ids, wts) =
                self.run_layer_traced(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
            cur = next_cur;
            traces.push(Inkling2SlotRouterTrace {
                slot: ip,
                physical_layer: ip,
                pass: 0,
                expert_ids: ids.into_iter().map(|e| e as u32).collect(),
                expert_weights: wts,
            });
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks_norm.clone();
        for pass in 0..self.meta.loop_count {
            let mut bank_norm: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Option<Vec<f32>> = None;
            if pass > 0 {
                let split_at = (prelude_blocks.len() + 1).min(blocks_norm.len());
                bank_norm.extend_from_slice(&blocks_norm[split_at..]);
                bank_out = Some(cur);
                cur = prelude.clone();
                blocks_norm = prelude_blocks.clone();
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                let (next_cur, ids, wts) = if pass == 0 {
                    self.run_layer_traced(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        None,
                        &mut slots[slot],
                    )?
                } else {
                    let loop_w = &self.loop_layers[ip - start];
                    let b_out = bank_out.as_deref().unwrap_or(&cur);
                    let msgs = mix_depth(&bank_norm, b_out, &loop_w.msg_query, 4, n_embd);
                    self.run_layer_traced(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        Some((&msgs, loop_w)),
                        &mut slots[slot],
                    )?
                };
                cur = next_cur;
                traces.push(Inkling2SlotRouterTrace {
                    slot,
                    physical_layer: ip,
                    pass,
                    expert_ids: ids.into_iter().map(|e| e as u32).collect(),
                    expert_weights: wts,
                });
            }
        }

        for (ip, slot_st) in slots.iter_mut().enumerate().take(n_phys).skip(end) {
            let (next_cur, ids, wts) =
                self.run_layer_traced(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
            cur = next_cur;
            traces.push(Inkling2SlotRouterTrace {
                slot: ip,
                physical_layer: ip,
                pass: 0,
                expert_ids: ids.into_iter().map(|e| e as u32).collect(),
                expert_weights: wts,
            });
        }
        Ok(traces)
    }

    /// Evaluates next-token FP32 logits for an exact token sequence (fresh reset state).
    pub fn eval_token_ids_logits(&self, tokens: &[TokenId]) -> CoreResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(CoreError::Config(
                "eval_token_ids_logits requires non-empty tokens",
            ));
        }
        if let Some(ref gpu) = self.resident_gpu {
            let _lease = gpu.acquire_session_lease()?;
            gpu.reset_state()?;
            let last = tokens.len() - 1;
            if last > 0 {
                let prefix: Vec<u32> = tokens[..last].iter().map(|t| t.0).collect();
                gpu.prefill_tokens(&prefix)?;
            }
            return gpu.step_logits(tokens[last].0);
        }
        let mut session = self.start_chat_session();
        let last = tokens.len() - 1;
        let mut logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            logits = self.forward_token(
                tok.0,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                i == last,
            )?;
            session.pos += 1;
        }
        Ok(logits)
    }

    /// Evaluates next-token FP32 logits for a text prompt (fresh reset state).
    pub fn eval_prompt_logits(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        let enc = self
            .tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))?;
        self.eval_token_ids_logits(&enc.tokens)
    }

    /// Returns cumulative `(spec_steps, spec_accepted_tokens)` observed on the resident DSpark
    /// speculative drafter (or `(0, 0)` when running pure autoregressive / CPU).
    #[must_use]
    pub fn dspark_stats(&self) -> (usize, usize) {
        self.resident_gpu
            .as_ref()
            .map_or((0, 0), ResidentInkling2Driver::dspark_stats)
    }

    /// Captures a reusable O(1) KV/SConv checkpoint of the current `session` for exact barge-in
    /// rollback during full-duplex real-time streaming.
    pub fn capture_realtime_checkpoint(
        &self,
        session: &Inkling2ChatSession,
    ) -> CoreResult<Inkling2DiyCheckpoint> {
        if let Some(ref gpu) = self.resident_gpu {
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            {
                let (pos, ckpt) = gpu.capture_checkpoint_handle()?;
                return Ok(Inkling2DiyCheckpoint {
                    pos,
                    cpu_slots: None,
                    gpu_ckpt: Some(ckpt),
                });
            }
            #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
            {
                let _ = gpu;
                return Err(CoreError::Unsupported(
                    "Inkling2 GPU realtime checkpoint requires Metal backend",
                ));
            }
        }
        Ok(Inkling2DiyCheckpoint {
            pos: session.pos,
            cpu_slots: Some(session.slots.clone()),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            gpu_ckpt: None,
        })
    }

    /// Restores `session` (and resident GPU KV/SConv buffers when active) to `checkpoint`,
    /// guaranteeing exact bit-aligned continuation after barge-in interruption.
    pub fn restore_realtime_checkpoint(
        &self,
        session: &mut Inkling2ChatSession,
        checkpoint: &Inkling2DiyCheckpoint,
    ) -> CoreResult<usize> {
        if let Some(ref gpu) = self.resident_gpu {
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            {
                let ckpt = checkpoint
                    .gpu_ckpt
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout(
                        "missing GPU checkpoint payload for resident Inkling2 restore",
                    ))?;
                let pos = gpu.restore_checkpoint_handle(ckpt)?;
                self.bump_resident_gpu_epoch();
                session.pos = pos;
                return Ok(pos);
            }
            #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
            {
                let _ = gpu;
                return Err(CoreError::Unsupported(
                    "Inkling2 GPU realtime restore requires Metal backend",
                ));
            }
        }
        let slots = checkpoint
            .cpu_slots
            .as_ref()
            .ok_or(CoreError::InvalidLayout(
                "missing CPU slots payload for Inkling2 restore",
            ))?;
        session.slots = slots.clone();
        session.pos = checkpoint.pos;
        Ok(session.pos)
    }

    /// Acquires the resident GPU session lease (`R09`) and restores `checkpoint` atomically so
    /// concurrent sessions cannot interleave between restore and epoch capture.
    pub fn restore_realtime_checkpoint_leased(
        &self,
        session: &mut Inkling2ChatSession,
        checkpoint: &Inkling2DiyCheckpoint,
    ) -> CoreResult<(usize, u64)> {
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(ResidentInkling2Driver::acquire_session_lease)
            .transpose()?;
        let pos = self.restore_realtime_checkpoint(session, checkpoint)?;
        let epoch = self.resident_gpu_epoch();
        Ok((pos, epoch))
    }

    /// Encodes a prompt string using the engine's embedded tokenizer.
    pub fn encode_text(&self, text: &str) -> CoreResult<Vec<TokenId>> {
        Ok(self
            .tokenizer
            .encode_bytes(text.as_bytes(), Some(text))?
            .tokens)
    }

    /// Decodes a single token ID's raw UTF-8 bytes via the engine's embedded tokenizer.
    pub fn decode_token_bytes(&self, token_id: u32) -> CoreResult<Vec<u8>> {
        Ok(self.tokenizer.token_bytes(TokenId(token_id))?.to_vec())
    }

    /// Returns the EOS token ID declared by this Inkling2 GGUF.
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Returns whether a sibling `mmproj-*.gguf` vision encoder is discoverable for this model.
    #[must_use]
    pub fn has_sibling_mmproj(&self) -> bool {
        discover_sibling_mmproj(&self.model_path).is_some()
    }

    /// Appends one incremental text chunk or image frame into a persistent `Inkling2ChatSession`
    /// without resetting prior KV/SConv history, returning the new sequence position.
    pub fn append_realtime_input(
        &self,
        session: &mut Inkling2ChatSession,
        text: Option<&str>,
        image_url_or_path: Option<&str>,
    ) -> CoreResult<usize> {
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(ResidentInkling2Driver::acquire_session_lease)
            .transpose()?;
        if let Some(src) = image_url_or_path {
            let encoder = self.get_or_load_vision_encoder(None)?;
            let vis = encoder.encode_image_url_or_path(src)?;
            if vis.hidden_dim != self.meta.embedding_length {
                return Err(CoreError::InvalidLayout(
                    "mmproj vision projection_dim does not match text embedding_length",
                ));
            }
            let apply_embd_norm =
                std::env::var("TV_INKLING2_VISION_NORM").ok().as_deref() == Some("1");
            let n_embd = self.meta.embedding_length;
            if let Some(ref gpu) = self.resident_gpu {
                gpu.prefill_embeddings(&vis.embeddings, n_embd, apply_embd_norm)?;
                session.pos = gpu.seq_pos()?;
            } else {
                for t in 0..vis.num_tokens {
                    let raw_emb = &vis.embeddings[t * n_embd..(t + 1) * n_embd];
                    let cur = if apply_embd_norm {
                        rms_norm_with_weight(raw_emb, &self.token_embd_norm, self.meta.rms_norm_eps)
                    } else {
                        raw_emb.to_vec()
                    };
                    let _ = self.forward_embedding(cur, session.pos, &mut session.slots, false)?;
                    session.pos += 1;
                }
            }
        }
        if let Some(txt) = text
            && !txt.is_empty()
        {
            let enc = self.tokenizer.encode_bytes(txt.as_bytes(), Some(txt))?;
            if let Some(ref gpu) = self.resident_gpu {
                let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
                gpu.prefill_tokens(&ids)?;
                session.pos = gpu.seq_pos()?;
            } else {
                for &tok in &enc.tokens {
                    let _ = self.forward_token(
                        tok.0,
                        session.pos,
                        &mut session.slots,
                        &mut session.emb_scratch,
                        false,
                    )?;
                    session.pos += 1;
                }
            }
        }
        Ok(session.pos)
    }

    /// Executes one full-duplex incremental streaming turn on a persistent `Inkling2ChatSession`:
    /// 1. Optionally encodes and prefills any raw visual frames (`PNG/BMP/PPM`) via sibling `mmproj`.
    /// 2. Incrementally prefills `[prepend_token_ids..., encode(prompt_text)...]` onto the existing
    ///    KV/SConv session without resetting prior history.
    /// 3. Captures ONE O(1) `turn_start_checkpoint` right after the input prefix (zero per-token
    ///    GPU buffer allocations during decode).
    /// 4. Greedily streams tokens via single-token GPU `step_argmax` (~8ms/tok on M5 Max), checking
    ///    `is_cancelled()` before every step so barge-in truncation completes in `< 20ms` and
    ///    continuation matches fresh recomputation 100% token-for-token.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_realtime_incremental_turn(
        &self,
        session: &mut Inkling2ChatSession,
        prepend_token_ids: &[u32],
        prompt_text: &str,
        pending_image_frames: &[Vec<u8>],
        max_tokens: usize,
        is_cancelled: &dyn Fn() -> bool,
        on_turn_start_ckpt: &mut dyn FnMut(Inkling2DiyCheckpoint),
        on_token: &mut dyn FnMut(u32, &str) -> CoreResult<()>,
    ) -> CoreResult<()> {
        self.stream_realtime_incremental_turn_with_options(
            session,
            prepend_token_ids,
            prompt_text,
            pending_image_frames,
            max_tokens,
            0.0,
            &[],
            is_cancelled,
            on_turn_start_ckpt,
            on_token,
        )
    }

    /// Executes one full-duplex incremental streaming turn on a persistent `Inkling2ChatSession`
    /// with explicit sampling `temperature` and streaming `stop_sequences` suppression while
    /// preserving O(1) GPU prefix/SConv rollback checkpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_realtime_incremental_turn_with_options(
        &self,
        session: &mut Inkling2ChatSession,
        prepend_token_ids: &[u32],
        prompt_text: &str,
        pending_image_frames: &[Vec<u8>],
        max_tokens: usize,
        temperature: f32,
        stop_sequences: &[String],
        is_cancelled: &dyn Fn() -> bool,
        on_turn_start_ckpt: &mut dyn FnMut(Inkling2DiyCheckpoint),
        on_token: &mut dyn FnMut(u32, &str) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let _ = self.stream_realtime_incremental_turn_with_chunks(
            session,
            None,
            prepend_token_ids,
            prompt_text,
            pending_image_frames,
            max_tokens,
            temperature,
            stop_sequences,
            is_cancelled,
            on_turn_start_ckpt,
            &mut |tok_ids, delta| {
                let last_tok = tok_ids.last().copied().unwrap_or(self.eos_token_id);
                on_token(last_tok, delta)
            },
        )?;
        Ok(())
    }

    /// Executes one full-duplex incremental streaming turn under a SINGLE resident GPU session
    /// lease (`R09`) covering stolen-GPU checkpoint restore, prefill, streaming decode, exact
    /// multi-token chunk ID tracking (`R08`), and end-of-turn checkpoint capture.
    ///
    /// Returns `(post_turn_gpu_epoch, end_of_turn_checkpoint)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_realtime_incremental_turn_with_chunks(
        &self,
        session: &mut Inkling2ChatSession,
        restore_if_stolen: Option<(u64, Option<&Inkling2DiyCheckpoint>)>,
        prepend_token_ids: &[u32],
        prompt_text: &str,
        pending_image_frames: &[Vec<u8>],
        max_tokens: usize,
        temperature: f32,
        stop_sequences: &[String],
        is_cancelled: &dyn Fn() -> bool,
        on_turn_start_ckpt: &mut dyn FnMut(Inkling2DiyCheckpoint),
        on_chunk: &mut dyn FnMut(&[u32], &str) -> CoreResult<()>,
    ) -> CoreResult<(u64, Option<Inkling2DiyCheckpoint>)> {
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(ResidentInkling2Driver::acquire_session_lease)
            .transpose()?;
        if let Some((last_epoch, maybe_ckpt)) = restore_if_stolen
            && self.resident_gpu.is_some()
            && session.pos > 0
        {
            let gpu_stolen = self.resident_gpu_epoch() != last_epoch
                || self
                    .resident_gpu_seq_pos()
                    .is_some_and(|p| p != session.pos);
            if gpu_stolen {
                if let Some(ckpt) = maybe_ckpt {
                    let _ = self.restore_realtime_checkpoint(session, ckpt)?;
                } else {
                    *session = self.start_chat_session();
                }
            }
        }
        if self.resident_gpu.is_some() {
            self.bump_resident_gpu_epoch();
        }
        let has_visual_frames = pending_image_frames.iter().any(|f| !f.is_empty());
        if session.pos == 0
            && (has_visual_frames || !prepend_token_ids.is_empty())
            && let Some(ref gpu) = self.resident_gpu
        {
            gpu.reset_live_state_preserve_prefix_cache()?;
        }

        let n_embd = self.meta.embedding_length;
        let apply_embd_norm = std::env::var("TV_INKLING2_VISION_NORM").ok().as_deref() == Some("1");
        let mut injected_visual = false;
        for raw_frame in pending_image_frames {
            if raw_frame.is_empty() {
                continue;
            }
            let encoder = self.get_or_load_vision_encoder(None)?;
            let vis = match encoder.encode_image_bytes(raw_frame) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if vis.hidden_dim != n_embd {
                return Err(CoreError::InvalidLayout(
                    "mmproj vision projection_dim does not match text embedding_length",
                ));
            }
            if let Some(ref gpu) = self.resident_gpu {
                gpu.prefill_embeddings(&vis.embeddings, n_embd, apply_embd_norm)?;
                session.pos = gpu.seq_pos()?;
            } else {
                for t in 0..vis.num_tokens {
                    let raw_emb = &vis.embeddings[t * n_embd..(t + 1) * n_embd];
                    let cur = if apply_embd_norm {
                        rms_norm_with_weight(raw_emb, &self.token_embd_norm, self.meta.rms_norm_eps)
                    } else {
                        raw_emb.to_vec()
                    };
                    let _ = self.forward_embedding(cur, session.pos, &mut session.slots, false)?;
                    session.pos += 1;
                }
            }
            injected_visual = true;
        }

        let mut input_tokens: Vec<u32> = Vec::with_capacity(prepend_token_ids.len() + 32);
        input_tokens.extend_from_slice(prepend_token_ids);
        if !prompt_text.is_empty() {
            let enc = self
                .tokenizer
                .encode_bytes(prompt_text.as_bytes(), Some(prompt_text))?;
            input_tokens.extend(enc.tokens.iter().map(|t| t.0));
        }
        if input_tokens.is_empty() && !injected_visual {
            let ckpt = self.capture_realtime_checkpoint(session).ok();
            return Ok((self.resident_gpu_epoch(), ckpt));
        }

        let use_sampling =
            (temperature.is_finite() && temperature > 0.0) || self.lm_head_lora.is_some();
        let sample_opts =
            crate::qwen4_agent_cache::Qwen4GenerateOptions::new(max_tokens, temperature);
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64
            ^ (session.pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (prompt_text.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut generated_ids: Vec<TokenId> = Vec::with_capacity(max_tokens);
        let valid_vocab = self.meta.vocab_size_unpadded;

        let sample_step = |engine: &Self,
                           session: &mut Inkling2ChatSession,
                           in_tok: u32,
                           generated: &[TokenId],
                           rng_state: &mut u64|
         -> CoreResult<u32> {
            if let Some(ref gpu) = engine.resident_gpu {
                let tok = if use_sampling {
                    let mut logits = if let Some(ref lora) = engine.lm_head_lora {
                        let (mut l, hidden) = gpu.step_logits_and_hidden(in_tok)?;
                        lora.apply_to_logits(&hidden, &mut l)?;
                        l
                    } else {
                        gpu.step_logits(in_tok)?
                    };
                    if valid_vocab < logits.len() {
                        logits.truncate(valid_vocab);
                    }
                    sample_inkling2_logits(&mut logits, generated, &sample_opts, None, rng_state)?
                } else {
                    gpu.step_argmax(in_tok)?
                };
                session.pos = gpu.seq_pos()?;
                Ok(tok)
            } else {
                if engine.lm_head_lora.is_some() {
                    return Err(CoreError::Unsupported(
                        "TV_INKLING2_LORA requires resident Metal Inkling2 session",
                    ));
                }
                let mut out = engine.forward_token(
                    in_tok,
                    session.pos,
                    &mut session.slots,
                    &mut session.emb_scratch,
                    true,
                )?;
                session.pos += 1;
                if valid_vocab < out.len() {
                    out.truncate(valid_vocab);
                }
                if use_sampling {
                    sample_inkling2_logits(&mut out, generated, &sample_opts, None, rng_state)
                } else {
                    Ok(out
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(engine.eos_token_id, |(idx, _)| idx as u32))
                }
            }
        };

        let mut next_tok: u32 = if !input_tokens.is_empty() {
            let last = input_tokens.len() - 1;
            if let Some(ref gpu) = self.resident_gpu {
                if session.pos == 0 && !injected_visual && prepend_token_ids.is_empty() {
                    let anchors =
                        self.compute_inkling2_prefix_anchors(prompt_text, &input_tokens, None);
                    let (_restored, cached_first) = gpu.prepare_prefill_with_prefix_cache(
                        &input_tokens,
                        &anchors,
                        !use_sampling,
                    )?;
                    if use_sampling {
                        sample_step(
                            self,
                            session,
                            input_tokens[last],
                            &generated_ids,
                            &mut rng_state,
                        )?
                    } else if let Some(tok) = cached_first {
                        session.pos = gpu.seq_pos()?;
                        tok
                    } else {
                        let tok = gpu.step_first_token(input_tokens[last])?;
                        session.pos = gpu.seq_pos()?;
                        tok
                    }
                } else {
                    if last > 0 {
                        gpu.prefill_tokens(&input_tokens[..last])?;
                    }
                    sample_step(
                        self,
                        session,
                        input_tokens[last],
                        &generated_ids,
                        &mut rng_state,
                    )?
                }
            } else {
                for &tok in &input_tokens[..last] {
                    let _ = self.forward_token(
                        tok,
                        session.pos,
                        &mut session.slots,
                        &mut session.emb_scratch,
                        false,
                    )?;
                    session.pos += 1;
                }
                sample_step(
                    self,
                    session,
                    input_tokens[last],
                    &generated_ids,
                    &mut rng_state,
                )?
            }
        } else {
            let seed_tok = self
                .tokenizer
                .encode_bytes(b"\n", Some("\n"))
                .ok()
                .and_then(|e| e.tokens.first().map(|t| t.0))
                .unwrap_or(0);
            sample_step(self, session, seed_tok, &generated_ids, &mut rng_state)?
        };

        // Capture ONE O(1) GPU checkpoint right after the input prefix (no per-token allocations!).
        let start_ckpt = self.capture_realtime_checkpoint(session)?;
        on_turn_start_ckpt(start_ckpt);

        let active_stops: Vec<&str> = stop_sequences
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        let end_msg_stop_tok = if active_stops.contains(&"<|end_message|>") {
            self.tokenizer
                .encode_bytes(b"<|end_message|>", Some("<|end_message|>"))
                .ok()
                .filter(|e| e.tokens.len() == 1)
                .map(|e| e.tokens[0].0)
        } else {
            None
        };
        let max_stop_len = active_stops.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut accumulated = String::new();
        let mut flushed_len = 0_usize;
        let mut pending_chunk_toks: Vec<u32> = Vec::new();
        let mut utf8_dec = tensvode_loader_tokenizer::Utf8TokenStreamDecoder::new();

        for step in 0..max_tokens {
            if is_cancelled() {
                return Err(CoreError::Cancelled("realtime barge-in cancelled"));
            }
            if next_tok == self.eos_token_id || end_msg_stop_tok == Some(next_tok) {
                break;
            }
            let piece_bytes = self.tokenizer.token_bytes(TokenId(next_tok))?;
            let delta_str = utf8_dec.push_bytes(piece_bytes);
            pending_chunk_toks.push(next_tok);

            if active_stops.is_empty() {
                if !delta_str.is_empty() {
                    on_chunk(&pending_chunk_toks, &delta_str)?;
                    pending_chunk_toks.clear();
                }
            } else {
                accumulated.push_str(&delta_str);
                let (emit_chunk, hit_stop) = advance_stop_window(
                    &accumulated,
                    &mut flushed_len,
                    &active_stops,
                    max_stop_len,
                );
                if hit_stop {
                    if !emit_chunk.is_empty() {
                        on_chunk(&pending_chunk_toks, emit_chunk)?;
                    }
                    pending_chunk_toks.clear();
                    break;
                }
                if !emit_chunk.is_empty() {
                    on_chunk(&pending_chunk_toks, emit_chunk)?;
                    pending_chunk_toks.clear();
                }
            }

            generated_ids.push(TokenId(next_tok));
            if step + 1 >= max_tokens {
                // Feed final token so persistent KV/SConv includes all emitted tokens for next turn.
                if !is_cancelled() {
                    if let Some(ref gpu) = self.resident_gpu {
                        let _ = gpu.step_argmax(next_tok)?;
                        session.pos = gpu.seq_pos()?;
                    } else {
                        let _ = self.forward_token(
                            next_tok,
                            session.pos,
                            &mut session.slots,
                            &mut session.emb_scratch,
                            false,
                        )?;
                        session.pos += 1;
                    }
                }
                break;
            }
            if is_cancelled() {
                return Err(CoreError::Cancelled("realtime barge-in cancelled"));
            }

            next_tok = sample_step(self, session, next_tok, &generated_ids, &mut rng_state)?;
        }
        if !is_cancelled() {
            let tail_utf8 = utf8_dec.flush();
            if active_stops.is_empty() {
                if !tail_utf8.is_empty() {
                    on_chunk(&pending_chunk_toks, &tail_utf8)?;
                    pending_chunk_toks.clear();
                }
            } else {
                accumulated.push_str(&tail_utf8);
                if flushed_len < accumulated.len() {
                    on_chunk(&pending_chunk_toks, &accumulated[flushed_len..])?;
                    pending_chunk_toks.clear();
                }
            }
        }
        let end_ckpt = self.capture_realtime_checkpoint(session).ok();
        let post_epoch = self.resident_gpu_epoch();
        Ok((post_epoch, end_ckpt))
    }

    /// Evaluates per-step `(base_logits[vocab_unpadded], epilogue_normed_hidden[n_embd])` across
    /// `tokens[..tokens.len()-1]` on the real resident Metal Inkling2 engine (`DIY10` recovery & blind eval).
    pub fn collect_sequence_logits_and_hidden(
        &self,
        tokens: &[TokenId],
    ) -> CoreResult<Vec<(Vec<f32>, Vec<f32>)>> {
        if tokens.len() < 2 {
            return Err(CoreError::Config(
                "collect_sequence_logits_and_hidden requires at least 2 tokens",
            ));
        }
        let gpu = self.resident_gpu.as_ref().ok_or(CoreError::Unsupported(
            "collect_sequence_logits_and_hidden requires resident Metal Inkling2 session",
        ))?;
        let _lease = gpu.acquire_session_lease()?;
        gpu.reset_state()?;
        let mut out = Vec::with_capacity(tokens.len() - 1);
        for &tok in &tokens[..tokens.len() - 1] {
            let pair = gpu.step_logits_and_hidden(tok.0)?;
            out.push(pair);
        }
        gpu.reset_state()?;
        Ok(out)
    }

    /// Computes exact teacher-forced mean NLL (nats/token) over `tokens` on the real Inkling2 model
    /// with an optional frozen-base [`Inkling2LmHeadLora`] adapter applied (`DIY10`).
    pub fn eval_tokens_mean_nll_with_lora(
        &self,
        tokens: &[TokenId],
        lora: Option<&Inkling2LmHeadLora>,
    ) -> CoreResult<(f64, usize)> {
        if tokens.len() < 2 {
            return Err(CoreError::Config(
                "eval_tokens_mean_nll_with_lora requires at least 2 tokens",
            ));
        }
        let gpu = self.resident_gpu.as_ref().ok_or(CoreError::Unsupported(
            "eval_tokens_mean_nll_with_lora requires resident Metal Inkling2 session",
        ))?;
        let _lease = gpu.acquire_session_lease()?;
        gpu.reset_state()?;
        let mut total_nll = 0.0_f64;
        let mut count = 0_usize;
        for pair in tokens.windows(2) {
            let inp = pair[0].0;
            let tgt = pair[1].0 as usize;
            let (mut logits, hidden) = gpu.step_logits_and_hidden(inp)?;
            if let Some(adapter) = lora {
                adapter.apply_to_logits(&hidden, &mut logits)?;
            }
            let valid_vocab = self.meta.vocab_size_unpadded.min(logits.len());
            if tgt >= valid_vocab {
                continue;
            }
            let max_v = logits
                .iter()
                .take(valid_vocab)
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0_f64;
            for &l in logits.iter().take(valid_vocab) {
                sum_exp += f64::from(l - max_v).exp();
            }
            let log_prob = f64::from(logits[tgt] - max_v) - sum_exp.ln();
            total_nll += -log_prob;
            count += 1;
        }
        gpu.reset_state()?;
        if count == 0 {
            return Err(CoreError::Config("no valid target tokens in sequence"));
        }
        Ok((total_nll / (count as f64), count))
    }

    /// Runs greedy generation on the real Inkling2 model with an optional frozen-base
    /// [`Inkling2LmHeadLora`] adapter applied on every step (`DIY10`).
    pub fn generate_greedy_with_lora(
        &self,
        prompt: &str,
        max_tokens: usize,
        lora: Option<&Inkling2LmHeadLora>,
    ) -> CoreResult<(String, Vec<u32>)> {
        let gpu = self.resident_gpu.as_ref().ok_or(CoreError::Unsupported(
            "generate_greedy_with_lora requires resident Metal Inkling2 session",
        ))?;
        let enc = self
            .tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))?;
        if enc.tokens.is_empty() {
            return Err(CoreError::Config("prompt encoded to zero tokens"));
        }
        let _lease = gpu.acquire_session_lease()?;
        gpu.reset_state()?;
        let last = enc.tokens.len() - 1;
        if last > 0 {
            let prefix: Vec<u32> = enc.tokens[..last].iter().map(|t| t.0).collect();
            gpu.prefill_tokens(&prefix)?;
        }
        let (mut logits, mut hidden) = gpu.step_logits_and_hidden(enc.tokens[last].0)?;
        let valid_vocab = self.meta.vocab_size_unpadded.min(logits.len());
        let mut generated_ids = Vec::with_capacity(max_tokens);
        let mut out_bytes = Vec::new();
        for _ in 0..max_tokens {
            if let Some(adapter) = lora {
                adapter.apply_to_logits(&hidden, &mut logits)?;
            }
            let next_tok = logits
                .iter()
                .take(valid_vocab)
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(self.eos_token_id, |(idx, _)| idx as u32);
            if next_tok == self.eos_token_id {
                break;
            }
            generated_ids.push(next_tok);
            out_bytes.extend_from_slice(self.tokenizer.token_bytes(TokenId(next_tok))?);
            let pair = gpu.step_logits_and_hidden(next_tok)?;
            logits = pair.0;
            hidden = pair.1;
        }
        gpu.reset_state()?;
        Ok((
            String::from_utf8_lossy(&out_bytes).into_owned(),
            generated_ids,
        ))
    }
}

const TVILORA1_MAGIC: &[u8; 8] = b"TVILORA1";

/// Compact, bit-exact reloadable frozen-base LM-head LoRA adapter for `Inkling2GgufEngine` (`DIY10`).
/// Computes `logits += (alpha / rank) * B * (A * epilogue_normed_hidden)` while keeping the base
/// GGUF/SafeTensors weights 100% immutable on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LmHeadLora {
    pub rank: usize,
    pub alpha: f32,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    /// Row-major `[rank, hidden_dim]`.
    pub a: Vec<f32>,
    /// Row-major `[vocab_size, rank]`.
    pub b: Vec<f32>,
}

impl Inkling2LmHeadLora {
    /// Applies the low-rank residual delta directly onto `logits` in place.
    pub fn apply_to_logits(&self, hidden: &[f32], logits: &mut [f32]) -> CoreResult<()> {
        if hidden.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "Inkling2LmHeadLora hidden_dim mismatch",
            ));
        }
        if self.rank == 0
            || self.a.len() != self.rank.saturating_mul(self.hidden_dim)
            || self.b.len() != self.vocab_size.saturating_mul(self.rank)
        {
            return Err(CoreError::InvalidLayout(
                "Inkling2LmHeadLora tensor shape mismatch",
            ));
        }
        let scale = self.alpha / (self.rank as f32);
        let mut z = vec![0.0_f32; self.rank];
        for (r, zr) in z.iter_mut().enumerate() {
            let row = &self.a[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            let mut acc = 0.0_f64;
            for (&w, &h) in row.iter().zip(hidden.iter()) {
                acc += f64::from(w) * f64::from(h);
            }
            *zr = (acc as f32) * scale;
        }
        let v_lim = self.vocab_size.min(logits.len());
        let r_dim = self.rank;
        for (v, slot) in logits.iter_mut().take(v_lim).enumerate() {
            let row = &self.b[v * r_dim..(v + 1) * r_dim];
            let mut acc = 0.0_f32;
            for (&bv, &zv) in row.iter().zip(z.iter()) {
                acc += bv * zv;
            }
            *slot += acc;
        }
        Ok(())
    }

    /// Serializes the adapter in deterministic little-endian `TVILORA1` binary format.
    pub fn save_file(&self, path: &Path) -> CoreResult<String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
        }
        let total = 24 + self.a.len().saturating_mul(4) + self.b.len().saturating_mul(4);
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(TVILORA1_MAGIC);
        buf.extend_from_slice(&(self.rank as u32).to_le_bytes());
        buf.extend_from_slice(&self.alpha.to_le_bytes());
        buf.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        for &v in &self.a {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let digest = tensvode_model_ir::sha256_hex(&buf);
        std::fs::write(path, &buf)
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))?;
        Ok(digest)
    }

    /// Loads and validates a `TVILORA1` binary adapter from disk.
    pub fn load_file(path: &Path) -> CoreResult<Self> {
        let raw = std::fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        if raw.len() < 24 || &raw[..8] != TVILORA1_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVILORA1 magic in Inkling2LmHeadLora file",
            ));
        }
        let rank = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let alpha = f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let hidden_dim = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let vocab_size = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
        let n_a = rank.saturating_mul(hidden_dim);
        let n_b = vocab_size.saturating_mul(rank);
        let expected_bytes = 24usize
            .saturating_add(n_a.saturating_mul(4))
            .saturating_add(n_b.saturating_mul(4));
        if raw.len() != expected_bytes || rank == 0 || !alpha.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "corrupted TVILORA1 header or payload length",
            ));
        }
        let mut off = 24;
        let mut a = Vec::with_capacity(n_a);
        for _ in 0..n_a {
            let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if !v.is_finite() {
                return Err(CoreError::NumericalFault("non-finite weight in TVILORA1 A"));
            }
            a.push(v);
            off += 4;
        }
        let mut b = Vec::with_capacity(n_b);
        for _ in 0..n_b {
            let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if !v.is_finite() {
                return Err(CoreError::NumericalFault("non-finite weight in TVILORA1 B"));
            }
            b.push(v);
            off += 4;
        }
        Ok(Self {
            rank,
            alpha,
            hidden_dim,
            vocab_size,
            a,
            b,
        })
    }
}

#[inline]
fn floor_char_boundary_safe(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// UTF-8 char-boundary-safe incremental stop-sequence window matcher.
/// Returns `(chunk_to_emit, stop_triggered)` and advances `*flushed_len` strictly on char boundaries.
fn advance_stop_window<'a>(
    accumulated: &'a str,
    flushed_len: &mut usize,
    active_stops: &[&str],
    max_stop_len: usize,
) -> (&'a str, bool) {
    let flushed = floor_char_boundary_safe(accumulated, *flushed_len);
    *flushed_len = flushed;
    let search_from = floor_char_boundary_safe(accumulated, flushed.saturating_sub(max_stop_len));
    let mut earliest_hit: Option<usize> = None;
    for &stop in active_stops {
        if let Some(rel) = accumulated[search_from..].find(stop) {
            let abs_pos = search_from + rel;
            earliest_hit = Some(match earliest_hit {
                Some(prev) => prev.min(abs_pos),
                None => abs_pos,
            });
        }
    }
    if let Some(hit_pos) = earliest_hit {
        let hit_safe = floor_char_boundary_safe(accumulated, hit_pos);
        let chunk = if hit_safe > flushed {
            &accumulated[flushed..hit_safe]
        } else {
            ""
        };
        *flushed_len = accumulated.len();
        return (chunk, true);
    }
    let tail = &accumulated[flushed..];
    let mut hold_bytes = 0_usize;
    for &stop in active_stops {
        let max_k = tail.len().min(stop.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            let start = tail.len() - k;
            if tail.is_char_boundary(start) && stop.starts_with(&tail[start..]) {
                hold_bytes = hold_bytes.max(k);
                break;
            }
        }
    }
    let emit_end =
        floor_char_boundary_safe(accumulated, accumulated.len().saturating_sub(hold_bytes));
    if emit_end > flushed {
        let chunk = &accumulated[flushed..emit_end];
        *flushed_len = emit_end;
        (chunk, false)
    } else {
        ("", false)
    }
}

#[cfg(test)]
mod utf8_stop_window_tests {
    use super::advance_stop_window;

    #[test]
    fn inkling2_stop_window_handles_russian_and_chinese_multibyte_without_panic() {
        // Reproduces exact prx-voice-client panic: byte 33 falls inside 2-byte Cyrillic 'п' (bytes 32..34)
        // when `flushed_len - max_stop_len` lands mid-codepoint!
        let cases: &[(&str, &[&str], &str)] = &[
            (
                "Привет, это тест перевода на русский язык.<|im_end|>ignored",
                &["<|im_end|>", "\n\n", "<｜end▁of▁sentence｜>"],
                "Привет, это тест перевода на русский язык.",
            ),
            (
                "你好世界，这是一段包含多字节字符的中文流式输出测试<｜end▁of▁sentence｜>尾部",
                &["<｜end▁of▁sentence｜>", "<|im_end|>", "</think>"],
                "你好世界，这是一段包含多字节字符的中文流式输出测试",
            ),
            (
                "Слово1 Слово2 Слово3 проверка многобайтовой границы###tail",
                &["###", "<|EOT|>"],
                "Слово1 Слово2 Слово3 проверка многобайтовой границы",
            ),
        ];

        for &(full, stops, expected) in cases {
            let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut accumulated = String::new();
            let mut flushed_len = 0_usize;
            let mut emitted = String::new();
            let mut hit = false;
            // Stream 1 Unicode char at a time so `flushed_len - max_stop_len` hits EVERY byte offset!
            for ch in full.chars() {
                accumulated.push(ch);
                let (chunk, stop_hit) =
                    advance_stop_window(&accumulated, &mut flushed_len, stops, max_stop_len);
                emitted.push_str(chunk);
                if stop_hit {
                    hit = true;
                    break;
                }
            }
            assert!(hit, "expected stop match for case `{expected}`");
            assert_eq!(emitted, expected);
        }
    }
}
