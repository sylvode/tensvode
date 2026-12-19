//! Complete real DeepSeek-V4.1-Flash-1214 forward pass and autoregressive generation engine
//! matching `/inference/model.py`, `/inference/kernel.py`, and `/inference/engram.py` across
//! both `R0` direct HF SafeTensors and `R1`/`R3`+ sealed `TVQPACK` v1.0 packages.
//!
//! Supports full 1M (`1,048,576`) context baseline via on-the-fly YaRN RoPE frequencies,
//! 4-stream Hyper-Connections (`1+19` Sinkhorn), all 4 heterogeneous attention classes
//! (`SWA-only`, `ratio=2 FP32 compressor + indexer`, `ratio=1 BF16 compressor + 2-level candidate
//! generator`, and `secondary indexer reuse`), SSD-paged L1/L14 Engram lookup & gated injection,
//! dual-bias `sqrtsoftplus` 384-expert MoE with `swiglu_limit=10.0` + `BeforeDownCast`, and
//! optional Apple Silicon Metal GPU acceleration (`ds41_real_metal`).

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    DS41_ENGRAM_DEAD, DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS, NgramHashState,
    ds41_engram_offsets, ds41_engram_primes, hc_pre,
};

use crate::ds41_real_config::{Ds41RealConfig, Ds41RuntimeTokenizer};
use crate::ds41_real_cuda::cuda_ds41_gpu_count;
use crate::ds41_real_metal::DS41_VERIFY_MAX_BATCH;
use crate::ds41_real_weights::Ds41WeightProvider;

#[path = "ds41_real_forward/attention.rs"]
mod attention;
#[path = "ds41_real_forward/layer_pipeline.rs"]
mod layer_pipeline;
#[path = "ds41_real_forward/math_kernels.rs"]
mod math_kernels;
#[path = "ds41_real_forward/moe_dispatch.rs"]
mod moe_dispatch;
#[path = "ds41_real_forward/session_kv.rs"]
mod session_kv;

use math_kernels::precompute_rope_inv_freqs;
pub(crate) use math_kernels::{
    act_quant_fp8_ue8m0_inplace, apply_rotary_emb_tail_sincos, bf16_round, cpu_wo_a_grouped,
    linear_batch_group_vecs, linear_batch_vecs, linear_vec, precompute_rope_sincos, rms_norm_bf16,
    sample_logits_deterministic,
};
pub use moe_dispatch::{
    ExpertSlotStatus, MoeExpertAvailabilityPolicy, MoeRoutingDecision,
    select_routed_experts_checked,
};
pub use session_kv::{
    Ds41SessionFullSnapshot, Ds41SessionRollback, Ds41SessionState, Ds41TurnRollback,
};

/// Result of a real DeepSeek-V4.1 forward/generation run.
#[derive(Clone, Debug)]
pub struct Ds41GenerateOutput {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub last_logits: Vec<f32>,
    pub text: String,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub verified_weight_bytes_read: usize,
    pub verified_engram_rows_read: usize,
    pub backend_label: &'static str,
}

/// Result of one `M = 2..=8` speculative verification cycle with atomic O(1) rollback.
#[derive(Clone, Debug)]
pub struct Ds41VerifyStepResult {
    /// Emitted new tokens for this cycle (`accepted_draft_count` accepted drafts + 1 bonus/correction token).
    pub emitted_tokens: Vec<u32>,
    /// Number of candidate draft tokens accepted (`0..=draft_len`, excluding `block[0]`).
    pub accepted_draft_count: usize,
    /// New committed sequence position after rollback (`start_pos + accepted_draft_count + 1`).
    pub new_pos: usize,
    /// Final emitted token (becomes `block[0]` of the next speculative cycle).
    pub next_token: u32,
    /// Backbone logits at the final accepted position (`vocab_size`).
    pub last_logits: Vec<f32>,
    /// Captured `dspark_target_layer_ids` hidden states for the `accepted_draft_count + 1`
    /// committed positions `[start_pos .. new_pos)` (`[keep][n_targets * dim]`).
    pub accepted_main_hiddens: Vec<Vec<f32>>,
}

/// Multi-token expert deduplication telemetry captured during batched verification.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ds41VerifyDedupStats {
    pub total_routed_slots: usize,
    pub unique_routed_experts: usize,
    pub layers_measured: usize,
}

/// Complete real DeepSeek-V4.1 inference engine backed by either `R0` SafeTensors or `R1`+ `TVQPACK`.
pub struct Ds41RealEngine {
    pub(super) cfg: Ds41RealConfig,
    pub(super) tokenizer: Ds41RuntimeTokenizer,
    pub(super) weights: Ds41WeightProvider,
    pub(super) swa_inv_freqs: Vec<f64>,
    pub(super) compress_inv_freqs: Vec<f64>,
    pub(super) engram_primes: [[u64; 24]; 2],
    pub(super) engram_offsets: [[u64; 24]; 2],
    pub(super) gpu_pipe_enabled: AtomicBool,
    pub(super) dedup_total_slots: AtomicUsize,
    pub(super) dedup_unique_experts: AtomicUsize,
    pub(super) dedup_layers_measured: AtomicUsize,
}

impl Ds41RealEngine {
    /// Opens an `R0` direct HuggingFace SafeTensors DeepSeek-V4.1 directory.
    pub fn open_hf_dir(dir: &Path) -> CoreResult<Self> {
        let cfg = Ds41RealConfig::from_dir(dir)?;
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        let weights = Ds41WeightProvider::open_hf_dir(dir, cfg.clone())?;
        Ok(Self::build(cfg, tokenizer, weights))
    }

    /// Opens a sealed `TVQPACK` v1.0 DeepSeek-V4.1 directory if it carries a full model tensor
    /// catalog (`__tvqpack__.tensor_catalog` + `assets/config.json`).
    pub fn try_open_tvqpack_dir(dir: &Path) -> CoreResult<Option<Self>> {
        let Ok(cfg) = Ds41RealConfig::from_dir(dir) else {
            return Ok(None);
        };
        let Some(weights) = Ds41WeightProvider::try_open_tvqpack(dir, cfg.clone())? else {
            return Ok(None);
        };
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        Ok(Some(Self::build(cfg, tokenizer, weights)))
    }

    fn build(
        cfg: Ds41RealConfig,
        tokenizer: Ds41RuntimeTokenizer,
        weights: Ds41WeightProvider,
    ) -> Self {
        let swa_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let compress_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let engram_primes = ds41_engram_primes();
        let engram_offsets = ds41_engram_offsets(&engram_primes);
        Self {
            cfg,
            tokenizer,
            weights,
            swa_inv_freqs,
            compress_inv_freqs,
            engram_primes,
            engram_offsets,
            gpu_pipe_enabled: AtomicBool::new(std::env::var_os("TV_DS41_DISABLE_PIPE").is_none()),
            dedup_total_slots: AtomicUsize::new(0),
            dedup_unique_experts: AtomicUsize::new(0),
            dedup_layers_measured: AtomicUsize::new(0),
        }
    }

    /// Returns `true` when Apple M5 / Metal 4 NAX Tensor Core batched kernels are active.
    #[must_use]
    pub fn metal4_nax_active() -> bool {
        crate::ds41_real_metal::metal4_nax_active()
    }

    /// Resets cumulative multi-token expert deduplication telemetry counters.
    pub fn reset_verify_dedup_stats(&self) {
        self.dedup_total_slots.store(0, Ordering::Relaxed);
        self.dedup_unique_experts.store(0, Ordering::Relaxed);
        self.dedup_layers_measured.store(0, Ordering::Relaxed);
    }

    /// Returns cumulative multi-token expert deduplication stats recorded by `Ds41VerifyPipe` / batched MoE.
    #[must_use]
    pub fn verify_dedup_stats(&self) -> Ds41VerifyDedupStats {
        Ds41VerifyDedupStats {
            total_routed_slots: self.dedup_total_slots.load(Ordering::Relaxed),
            unique_routed_experts: self.dedup_unique_experts.load(Ordering::Relaxed),
            layers_measured: self.dedup_layers_measured.load(Ordering::Relaxed),
        }
    }

    #[must_use]
    pub(crate) fn swa_inv_freqs(&self) -> &[f64] {
        &self.swa_inv_freqs
    }

    /// Enables or disables the 1-sync-per-layer pipelined Metal decode path (default: enabled).
    pub fn set_gpu_pipe_enabled(&self, enabled: bool) {
        self.gpu_pipe_enabled.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether the pipelined Metal decode path is currently enabled.
    #[must_use]
    pub fn is_gpu_pipe_enabled(&self) -> bool {
        self.gpu_pipe_enabled.load(Ordering::Relaxed)
    }

    #[must_use]
    pub const fn config(&self) -> &Ds41RealConfig {
        &self.cfg
    }

    #[must_use]
    pub const fn tokenizer(&self) -> &Ds41RuntimeTokenizer {
        &self.tokenizer
    }

    #[must_use]
    pub const fn weights(&self) -> &Ds41WeightProvider {
        &self.weights
    }

    /// Returns the number of live NVIDIA CUDA GPUs participating in DS41 Expert Parallelism (`0` if inactive).
    #[must_use]
    pub fn cuda_ep_gpu_count() -> usize {
        cuda_ds41_gpu_count()
    }

    #[must_use]
    pub fn backend_label(&self) -> &'static str {
        let is_metal = cfg!(all(
            any(target_os = "macos", target_os = "ios"),
            feature = "metal"
        ));
        if is_metal {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-metal"
            } else {
                "hf-ds41-r0-metal"
            };
        }
        let cuda_gpus = cuda_ds41_gpu_count();
        if cuda_gpus >= 2 {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-cuda-ep"
            } else {
                "hf-ds41-r0-cuda-ep"
            };
        }
        if cuda_gpus == 1 {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-cuda"
            } else {
                "hf-ds41-r0-cuda"
            };
        }
        if self.weights.is_tvqpack() {
            "tvqpack-ds41-cpu"
        } else {
            "hf-ds41-r0-cpu"
        }
    }

    #[must_use]
    pub fn new_session(&self) -> Ds41SessionState {
        Ds41SessionState::new(&self.cfg, &self.tokenizer)
    }

    /// Computes Engram row IDs for each token in `input_ids` for every configured Engram layer.
    pub(super) fn compute_engram_hashes(
        &self,
        input_ids: &[u32],
        state: &mut NgramHashState,
        recorder: Option<&mut Vec<NgramHashState>>,
    ) -> Vec<Vec<Vec<u64>>> {
        let n_eng_layers = self.cfg.engram_layer_ids.len();
        let n_cols = self.cfg.engram_n_hash_cols();
        if n_eng_layers == 0 || n_cols == 0 {
            return Vec::new();
        }
        let mults = [DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS];
        let comp_map = self.tokenizer.engram_compressed_map();
        let mut out = Vec::with_capacity(input_ids.len());
        let mut rec = recorder;

        for &raw_id in input_ids {
            let is_text = raw_id != self.cfg.image_token_id;
            let comp_id = if is_text {
                comp_map.get(raw_id as usize).copied().unwrap_or(0)
            } else {
                0
            };
            let window = state.step(comp_id, is_text);
            if let Some(ref mut hist) = rec {
                hist.push(*state);
            }
            let mut per_layer = Vec::with_capacity(n_eng_layers);
            for l_idx in 0..n_eng_layers {
                let m = mults[l_idx % 2];
                let p0 = window[0].wrapping_mul(m[0]);
                let p1 = window[1].wrapping_mul(m[1]);
                let p2 = window[2].wrapping_mul(m[2]);
                let p3 = window[3].wrapping_mul(m[3]);
                let hashes = [p0 ^ p1, (p0 ^ p1) ^ p2, ((p0 ^ p1) ^ p2) ^ p3];
                let row_cap = self
                    .cfg
                    .engram_num_embeddings
                    .get(l_idx)
                    .copied()
                    .unwrap_or(1)
                    .max(1);
                let mut cols = Vec::with_capacity(n_cols);
                for c in 0..n_cols {
                    let ord = (c / self.cfg.engram_n_heads.max(1)).min(2);
                    let h_val = hashes[ord];
                    let row_id = if c < 24 && l_idx < 2 && row_cap > 16_000_000 {
                        let prime = self.engram_primes[l_idx][c];
                        let rem = h_val.rem_euclid(prime as i64) as u64;
                        self.engram_offsets[l_idx][c] + rem
                    } else {
                        h_val.rem_euclid(row_cap as i64) as u64
                    };
                    cols.push(row_id);
                }
                per_layer.push(cols);
            }
            out.push(per_layer);
        }
        let _ = DS41_ENGRAM_DEAD;
        out
    }

    /// Executes a full exact 40-layer (or 8-layer micro) forward step over `input_ids` starting at
    /// `start_pos`, returning the final-position FP32 vocabulary logits `[vocab_size]`.
    pub fn forward_logits(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }

        // 32K -> 1M O(1)-activation Chunked GPU Prefill: stream prompts longer than `chunk_cap`
        // (`<= DS41_VERIFY_MAX_BATCH` and `<= sliding_window`) through Metal 4 NAX `Ds41VerifyPipe`
        // (GPU RoPE + GPU 4-stream HC + GPU Sparse Attn + Dedup MoE) while projecting `lm_head`
        // ONLY on the final chunk!
        let chunk_cap = DS41_VERIFY_MAX_BATCH.min(self.cfg.sliding_window.max(1));
        if input_ids.len() > chunk_cap {
            let mut offset = 0_usize;
            while offset < input_ids.len() {
                let rem = input_ids.len() - offset;
                let take = rem.min(chunk_cap);
                let is_last = offset + take == input_ids.len();
                let (h_streams, pre_mixes, maybe_logits, _) = self.forward_layers_impl(
                    &input_ids[offset..offset + take],
                    start_pos + offset,
                    0..self.cfg.num_hidden_layers,
                    session,
                    is_last,
                    false,
                )?;
                if is_last {
                    if let Some(mut logits_all) = maybe_logits
                        && let Some(last) = logits_all.pop()
                    {
                        return Ok(last);
                    }
                    let last = take - 1;
                    let final_h = hc_pre(&h_streams[last], &pre_mixes[last], self.cfg.hidden_size)?;
                    let norm_w = self.weights.load_final_norm()?;
                    let final_normed = rms_norm_bf16(&final_h, &norm_w, self.cfg.rms_norm_eps);
                    let lm_head = self.weights.load_lm_head()?;
                    return linear_vec(&final_normed, &lm_head, false);
                }
                offset += take;
            }
        }

        // Execute all layers through the pipelined zero-sync Metal path + 0-sync `lm_head`.
        let (h_streams, pre_mixes, maybe_logits, _) = self.forward_layers_impl(
            input_ids,
            start_pos,
            0..self.cfg.num_hidden_layers,
            session,
            true,
            false,
        )?;
        if let Some(mut logits_all) = maybe_logits
            && let Some(last) = logits_all.pop()
        {
            return Ok(last);
        }

        // Fallback / prefill: collapse final 4 streams with last layer's `ffn_pre`, apply final RMSNorm, project `lm_head`.
        let last = input_ids.len() - 1;
        let final_h = hc_pre(&h_streams[last], &pre_mixes[last], self.cfg.hidden_size)?;
        let norm_w = self.weights.load_final_norm()?;
        let final_normed = rms_norm_bf16(&final_h, &norm_w, self.cfg.rms_norm_eps);
        let lm_head = self.weights.load_lm_head()?;
        linear_vec(&final_normed, &lm_head, false)
    }

    /// Executes a single-pass forward through all layers WITHOUT running `lm_head`, returning
    /// the final-position RMSNorm hidden state `[hidden_size]` directly from model weights.
    pub fn forward_final_norm_hidden(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_final_norm_hidden",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_final_norm_hidden",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }
        let chunk_cap = DS41_VERIFY_MAX_BATCH.min(self.cfg.sliding_window.max(1));
        let mut offset = 0_usize;
        while offset < input_ids.len() {
            let rem = input_ids.len() - offset;
            let take = rem.min(chunk_cap);
            let is_last = offset + take == input_ids.len();
            let (h_streams, pre_mixes, _, _) = self.forward_layers_impl(
                &input_ids[offset..offset + take],
                start_pos + offset,
                0..self.cfg.num_hidden_layers,
                session,
                false,
                false,
            )?;
            if is_last {
                let last = take - 1;
                let final_h = hc_pre(&h_streams[last], &pre_mixes[last], self.cfg.hidden_size)?;
                let norm_w = self.weights.load_final_norm()?;
                return Ok(rms_norm_bf16(&final_h, &norm_w, self.cfg.rms_norm_eps));
            }
            offset += take;
        }
        Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "Ds41RealEngine::forward_final_norm_hidden",
            "unreachable empty chunk loop",
        ))
    }

    /// Executes a batched forward step over `input_ids` (`M = 1..=8` speculative verification or
    /// arbitrary prefill) starting at `start_pos`, returning FP32 vocabulary logits `[M][vocab_size]`
    /// for EVERY position in `input_ids`.
    ///
    /// When `2 <= M <= DS41_VERIFY_MAX_BATCH && start_pos > 0`, engages [`Ds41VerifyPipe`] with
    /// Metal 4 NAX Tensor Cores, multi-token GPU expert deduplication, and 0-extra-sync `lm_head`.
    pub fn forward_batch_logits(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let (logits, _) =
            self.forward_batch_logits_with_hiddens(input_ids, start_pos, session, false)?;
        Ok(logits)
    }

    /// Same as [`Self::forward_batch_logits`], additionally returning `main_hiddens`
    /// (`[M][n_targets * dim]`) captured from `cfg.dspark_target_layer_ids` (`[37, 38, 39]`)
    /// matching `inference/model.py` lines 1268-1275 for the DSpark `mtp.0..2` drafter.
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_batch_logits_with_hiddens(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
        capture_target_layers: bool,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_batch_logits",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_batch_logits",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }
        // Chunked GPU prefill for long sequences (`32K -> 1M` baseline) keeps activation RAM O(1)
        // and runs every chunk on GPU RoPE + 4-stream HC + Sparse Attn + Dedup MoE.
        let chunk_cap = DS41_VERIFY_MAX_BATCH.min(self.cfg.sliding_window.max(1));
        if input_ids.len() > chunk_cap {
            let mut all_logits = Vec::with_capacity(input_ids.len());
            let mut all_hiddens = if capture_target_layers {
                Vec::with_capacity(input_ids.len())
            } else {
                Vec::new()
            };
            let mut offset = 0_usize;
            while offset < input_ids.len() {
                let take = (input_ids.len() - offset).min(chunk_cap);
                let (mut chunk_logits, mut chunk_hiddens) = self
                    .forward_batch_logits_with_hiddens(
                        &input_ids[offset..offset + take],
                        start_pos + offset,
                        session,
                        capture_target_layers,
                    )?;
                all_logits.append(&mut chunk_logits);
                if capture_target_layers {
                    all_hiddens.append(&mut chunk_hiddens);
                }
                offset += take;
            }
            return Ok((all_logits, all_hiddens));
        }

        let (h_streams, pre_mixes, maybe_logits, main_hiddens) = self.forward_layers_impl(
            input_ids,
            start_pos,
            0..self.cfg.num_hidden_layers,
            session,
            true,
            capture_target_layers,
        )?;
        if let Some(logits_all) = maybe_logits {
            return Ok((logits_all, main_hiddens));
        }
        let norm_w = self.weights.load_final_norm()?;
        let lm_head = self.weights.load_lm_head()?;
        let mut normed_all = Vec::with_capacity(input_ids.len());
        for t in 0..input_ids.len() {
            let fh = hc_pre(&h_streams[t], &pre_mixes[t], self.cfg.hidden_size)?;
            normed_all.push(rms_norm_bf16(&fh, &norm_w, self.cfg.rms_norm_eps));
        }
        let logits_all = linear_batch_vecs(&normed_all, &lm_head, false)?;
        Ok((logits_all, main_hiddens))
    }

    /// Executes one atomic speculative verification cycle over `block_ids = [cur_tok, d1, ..., dK]`
    /// (`2 <= block_ids.len() <= DS41_VERIFY_MAX_BATCH`) at `start_pos > 0`:
    /// 1. Takes an O(1) rollback snapshot (`< 650 KB` even at 1M context).
    /// 2. Verifies all `M` tokens in ONE batched Metal 4 NAX + expert-deduplicated forward pass.
    /// 3. Compares `d_i` (`block_ids[i + 1]`) against exact backbone prediction from `logits[i]`.
    /// 4. Atomically rolls back ONLY rejected suffix slots `[accepted + 1 .. M)`.
    /// 5. Always emits `accepted_draft_count + 1` verified tokens (accepted drafts + bonus/correction).
    pub fn verify_draft_block(
        &self,
        block_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
        temperature: f32,
        capture_target_layers: bool,
    ) -> CoreResult<Ds41VerifyStepResult> {
        let m = block_ids.len();
        if !(2..=DS41_VERIFY_MAX_BATCH).contains(&m) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::verify_draft_block",
                format!("verify block length {m} must be in 2..={DS41_VERIFY_MAX_BATCH}"),
            ));
        }
        if start_pos == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::verify_draft_block",
                "verify_draft_block requires start_pos > 0 (prefill first)",
            ));
        }
        let snap = session.snapshot_for_verify(start_pos, m, &self.cfg);
        let (logits_all, mut main_hiddens) = self.forward_batch_logits_with_hiddens(
            block_ids,
            start_pos,
            session,
            capture_target_layers,
        )?;
        let draft_len = m - 1;
        let mut emitted = Vec::with_capacity(m);
        let mut accepted_drafts = 0_usize;
        let mut last_idx = 0_usize;

        for i in 0..draft_len {
            let pos_next = start_pos + i + 1;
            let target_tok =
                sample_logits_deterministic(&logits_all[i], temperature, pos_next as u64);
            if target_tok == block_ids[i + 1] {
                emitted.push(target_tok);
                accepted_drafts += 1;
                last_idx = i + 1;
            } else {
                emitted.push(target_tok);
                last_idx = i;
                break;
            }
        }
        if accepted_drafts == draft_len {
            let pos_bonus = start_pos + m;
            let bonus_tok =
                sample_logits_deterministic(&logits_all[draft_len], temperature, pos_bonus as u64);
            emitted.push(bonus_tok);
            last_idx = draft_len;
        }

        let keep = accepted_drafts + 1;
        session.rollback_to(snap, keep, &self.cfg);
        if main_hiddens.len() > keep {
            main_hiddens.truncate(keep);
        }
        let next_token = emitted.last().copied().unwrap_or(self.cfg.eos_token_id);
        Ok(Ds41VerifyStepResult {
            emitted_tokens: emitted,
            accepted_draft_count: accepted_drafts,
            new_pos: start_pos + keep,
            next_token,
            last_logits: logits_all[last_idx].clone(),
            accepted_main_hiddens: main_hiddens,
        })
    }

    /// Executes `embed -> layers[layer_range]` and returns the 4-stream hidden states + `pre_mix`
    /// vectors (used by full `forward_logits` and partial-shard layer verification).
    #[allow(clippy::type_complexity)]
    pub fn forward_layers_range(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        session: &mut Ds41SessionState,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
        let (h_streams, pre_mixes, _, _) =
            self.forward_layers_impl(input_ids, start_pos, layer_range, session, false, false)?;
        Ok((h_streams, pre_mixes))
    }
}
