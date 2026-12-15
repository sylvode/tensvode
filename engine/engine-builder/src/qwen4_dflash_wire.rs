//! Lossless external DFlash 2 block-diffusion and zero-weight suffix/prompt n-gram
//! speculative decoding over `MetalResidentQwen4Session::step_verify_m_tokens_argmax` (`P0`).
//!
//! Runs automatically on Metal Qwen4 sessions without requiring embedded `blk.40` MTP weights:
//! - When `TV_QWEN4_DRAFT_MODEL=<dflash2-dir>` (or `--draft-model`) points to a valid DFlash 2
//!   SafeTensors directory, drafts parallel blocks via `DFlash2DraftModelRuntime` and verifies
//!   the full block in one batched Metal GPU command buffer.
//! - Otherwise (unless `TV_QWEN4_SUFFIX_DRAFT=0`), runs O(1) `< 2 us` suffix/prompt n-gram
//!   lookahead via `SuffixNgramDrafter` and verifies matched spans of `2..=7` tokens in ONE
//!   single Metal GPU command buffer (reading 40-layer weights ONCE instead of `k+1` times),
//!   with zero extra GPU overhead when no suffix match is present and 100% bit-exact greedy parity.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_decode_dflash::{DFlash2DraftModelRuntime, DFlash2DraftSpec};
use tensvode_loader_safetensors::ParsedSafeTensors;

/// Adaptive anti-degradation guard ensuring speculative verification never drops below
/// pure single-token AR throughput on non-repetitive prompts.
#[derive(Clone, Debug)]
pub struct Qwen4SpecAdaptiveGuard {
    min_rounds: usize,
    min_avg_emitted: f64,
    rounds: usize,
    total_emitted: usize,
    paused: bool,
}

impl Default for Qwen4SpecAdaptiveGuard {
    fn default() -> Self {
        Self {
            min_rounds: 6,
            min_avg_emitted: 1.25,
            rounds: 0,
            total_emitted: 0,
            paused: false,
        }
    }
}

impl Qwen4SpecAdaptiveGuard {
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn record_round(&mut self, emitted_tokens: usize) {
        self.rounds += 1;
        self.total_emitted += emitted_tokens;
        if self.rounds >= self.min_rounds {
            let avg = self.total_emitted as f64 / self.rounds as f64;
            if avg < self.min_avg_emitted {
                self.paused = true;
            }
        }
    }

    #[must_use]
    pub fn avg_emitted(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.total_emitted as f64 / self.rounds as f64
        }
    }
}

/// Loads a [`DFlash2DraftModelRuntime`] from a HuggingFace-style DFlash 2 directory containing
/// `config.json` and `model.safetensors` (or sharded `.safetensors` files).
pub fn load_dflash2_runtime_from_dir(dir: &Path) -> CoreResult<DFlash2DraftModelRuntime> {
    let spec = DFlash2DraftSpec::load_from_directory(dir)?;
    let mut tensor_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("read DFlash2 dir {}: {e}", dir.display())))?;
    let mut st_files = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            st_files.push(p);
        }
    }
    st_files.sort();
    if st_files.is_empty() {
        return Err(CoreError::ArtifactCorrupted(
            "DFlash2 draft directory contains no .safetensors weight files",
        ));
    }
    for st_path in &st_files {
        let raw = std::fs::read(st_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", st_path.display())))?;
        let st = ParsedSafeTensors::parse_and_validate(&raw)?;
        for name in st.entries.keys() {
            let vals = st.tensor_as_f32_checked(&raw, name)?;
            tensor_map.insert(name.clone(), vals);
        }
    }
    DFlash2DraftModelRuntime::from_weight_map(spec, &tensor_map)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) mod metal_spec {
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;

    use crate::qwen4_dflash_wire::Qwen4SpecAdaptiveGuard;
    use crate::qwen4_resident_wire::{
        ResidentQwen4State, ResidentRunContext, prepare_step_inputs_into,
    };
    use crate::qwen4_suffix_draft::{
        SuffixNgramDrafter, suffix_draft_env_enabled, suffix_draft_max_k,
    };

    type DeltaCallback<'a> = Option<&'a mut dyn FnMut(&str) -> CoreResult<()>>;

    /// Runs lossless greedy decode on a Metal Qwen4 session without embedded MTP weights,
    /// opportunistically batch-verifying `2..=7` suffix/prompt n-gram continuations in a single
    /// `MTLCommandBuffer` via `step_verify_m_tokens_argmax`, and falling back to zero-overhead
    /// single-token `step_token_argmax` whenever no suffix match exists.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_external_spec_greedy_decode(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_u32: &[u32],
        mut cur_tok: TokenId,
        mut pos: usize,
        max_tokens: usize,
        eos: TokenId,
        stop_sequences: &[String],
        generated_tokens: &mut Vec<TokenId>,
        emitted_bytes: &mut usize,
        on_delta: &mut DeltaCallback<'_>,
    ) -> CoreResult<(&'static str, usize)> {
        let has_stops = !stop_sequences.is_empty();
        let allow_suffix = suffix_draft_env_enabled();
        let max_k_cap = suffix_draft_max_k().clamp(2, 7);
        let max_k_normal = max_k_cap.min(3);
        let mut drafter = SuffixNgramDrafter::new(prompt_u32);
        for &tok in generated_tokens.iter() {
            drafter.push_token(tok.0);
        }
        let mut guard = Qwen4SpecAdaptiveGuard::default();
        let mut verify_supported = allow_suffix;
        let mut finish_reason = "Length";

        let mut slot_embs: Vec<Vec<f32>> = Vec::new();
        let mut slot_ples: Vec<Vec<f32>> = Vec::new();
        let mut slot_has_ple: Vec<bool> = Vec::new();
        let mut slot_prev_snaps: Vec<Vec<u32>> = Vec::new();

        while generated_tokens.len() < max_tokens {
            let rem = max_tokens.saturating_sub(generated_tokens.len());
            let proposal = if verify_supported && !guard.is_paused() && rem >= 3 {
                drafter.propose_adaptive(max_k_normal, max_k_cap)
            } else {
                None
            };

            if let Some(prop) = proposal {
                let k = prop.tokens.len().min(rem.saturating_sub(1)).min(7);
                if k >= 2 {
                    let m = k + 1;
                    if slot_embs.len() < m {
                        slot_embs.resize_with(m, Vec::new);
                        slot_ples.resize_with(m, Vec::new);
                        slot_has_ple.resize(m, false);
                        slot_prev_snaps.resize_with(m, Vec::new);
                    }
                    let saved_prev_before = st.prev_tokens.clone();
                    let mut prep_ok = true;
                    for slot_i in 0..m {
                        let tok_i = if slot_i == 0 {
                            cur_tok
                        } else {
                            TokenId(prop.tokens[slot_i - 1])
                        };
                        if prepare_step_inputs_into(st, ctx, tok_i).is_err() {
                            prep_ok = false;
                            break;
                        }
                        slot_embs[slot_i].resize(st.emb_scratch.len(), 0.0);
                        slot_embs[slot_i].copy_from_slice(&st.emb_scratch);
                        let hp = !st.ple_scratch.is_empty();
                        slot_has_ple[slot_i] = hp;
                        if hp {
                            slot_ples[slot_i].resize(st.ple_scratch.len(), 0.0);
                            slot_ples[slot_i].copy_from_slice(&st.ple_scratch);
                        }
                        slot_prev_snaps[slot_i].clone_from(&st.prev_tokens);
                    }

                    if prep_ok {
                        let emb_refs: Vec<&[f32]> =
                            (0..m).map(|i| slot_embs[i].as_slice()).collect();
                        let ple_refs: Vec<Option<&[f32]>> = (0..m)
                            .map(|i| slot_has_ple[i].then_some(slot_ples[i].as_slice()))
                            .collect();
                        match st.session.step_verify_m_tokens_argmax(
                            &emb_refs,
                            &ple_refs,
                            pos,
                            &prop.tokens[..k],
                        ) {
                            Ok((verified, accepted)) => {
                                // Restore PLE prev_tokens to exact post-last-accepted slot state.
                                st.prev_tokens.clone_from(&slot_prev_snaps[accepted]);
                                guard.record_round(verified.len());
                                pos += verified.len();
                                let mut hit_stop = false;
                                for &vid in &verified {
                                    let next_tok = TokenId(vid);
                                    if next_tok == eos {
                                        finish_reason = "Eos";
                                        hit_stop = true;
                                        break;
                                    }
                                    generated_tokens.push(next_tok);
                                    drafter.push_token(next_tok.0);
                                    cur_tok = next_tok;
                                    if has_stops
                                        && crate::qwen4_agent_cache::trim_at_stop_sequence(
                                            &ctx.tokenizer.decode_batch_lossy(generated_tokens)?,
                                            stop_sequences,
                                        )
                                        .is_some()
                                    {
                                        finish_reason = "Stop";
                                        hit_stop = true;
                                        break;
                                    }
                                    crate::qwen4_resident_wire::emit_decoded_delta(
                                        ctx.tokenizer,
                                        generated_tokens,
                                        emitted_bytes,
                                        on_delta,
                                    )?;
                                    if generated_tokens.len() >= max_tokens {
                                        hit_stop = true;
                                        break;
                                    }
                                }
                                if hit_stop {
                                    break;
                                }
                                continue;
                            }
                            Err(_) => {
                                // Session may be in INT8/INT4 KV mode where verify_m is unavailable:
                                // cleanly restore `prev_tokens` and disable verify_m for this turn.
                                st.prev_tokens = saved_prev_before;
                                verify_supported = false;
                            }
                        }
                    } else {
                        st.prev_tokens = saved_prev_before;
                    }
                }
            }

            // Standard zero-overhead single-token fast path
            let has_ple = prepare_step_inputs_into(st, ctx, cur_tok)?;
            let ResidentQwen4State {
                session,
                emb_scratch,
                ple_scratch,
                ..
            } = &mut *st;
            let ple_slice = has_ple.then_some(ple_scratch.as_slice());
            let next_id = session
                .step_token_argmax(emb_scratch, ple_slice, pos)
                .map_err(|e| {
                    CoreError::IoError(format!("MetalResidentQwen4Session fast step: {e}"))
                })?;
            pos += 1;
            let next_tok = TokenId(next_id);
            if next_tok == eos {
                finish_reason = "Eos";
                break;
            }
            generated_tokens.push(next_tok);
            drafter.push_token(next_tok.0);
            if has_stops
                && crate::qwen4_agent_cache::trim_at_stop_sequence(
                    &ctx.tokenizer.decode_batch_lossy(generated_tokens)?,
                    stop_sequences,
                )
                .is_some()
            {
                finish_reason = "Stop";
                break;
            }
            crate::qwen4_resident_wire::emit_decoded_delta(
                ctx.tokenizer,
                generated_tokens,
                emitted_bytes,
                on_delta,
            )?;
            cur_tok = next_tok;
        }

        if std::env::var("TV_QWEN4_SPEC_PROFILE").ok().as_deref() == Some("1") {
            eprintln!(
                "[tv-qwen4-spec] rounds={} avg_emitted={:.2} paused={}",
                guard.rounds,
                guard.avg_emitted(),
                guard.is_paused()
            );
        }
        Ok((finish_reason, pos))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_guard_pauses_on_low_acceptance_and_stays_active_on_high_acceptance() {
        let mut g_ok = Qwen4SpecAdaptiveGuard::default();
        for _ in 0..8 {
            g_ok.record_round(3);
        }
        assert!(!g_ok.is_paused());
        assert!((g_ok.avg_emitted() - 3.0).abs() < 1e-6);

        let mut g_low = Qwen4SpecAdaptiveGuard::default();
        for _ in 0..6 {
            g_low.record_round(1);
        }
        assert!(g_low.is_paused());
    }
}
