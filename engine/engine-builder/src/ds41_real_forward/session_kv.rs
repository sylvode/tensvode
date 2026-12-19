//! DeepSeek-V4.1 1M-context packed KV/indexer caches and O(1) atomic session rollback.

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    NgramHashState, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp8_e4m3_to_f32, ue8m0_to_f32,
};

use super::math_kernels::*;
use crate::ds41_real_config::{Ds41RealConfig, Ds41RuntimeTokenizer};
use crate::ds41_real_metal::Ds41WeightBuf;

/// Per-layer compressor state holding partial groups across decode steps (`ratio > 1`).
#[derive(Clone, Debug)]
pub(super) struct CompressorState {
    pub(super) kv_state: Vec<f32>,
    pub(super) score_state: Vec<f32>,
}

impl CompressorState {
    pub(super) fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            kv_state: vec![0.0_f32; ratio * head_dim],
            score_state: vec![f32::NEG_INFINITY; ratio * head_dim],
        }
    }
}

/// Native packed `FP4 E2M1 + E4M3(G=16)` compressed shared KV cache stored directly in UMA
/// [`Ds41WeightBuf`] (`288 B/slot` for `hd=512`, **`755 MB` total across all 4 KV source layers
/// at full 1M context**; zero-copy readable by GPU `tv_ds41_sparse_attn_64h`).
pub(crate) struct PackedCompressKvCache {
    pub(super) head_dim: usize,
    pub(super) packed_row: usize,
    pub(super) scale_row: usize,
    pub(super) len: usize,
    pub(super) cap: usize,
    pub(super) packed: Ds41WeightBuf,
    pub(super) scales: Ds41WeightBuf,
}

impl PackedCompressKvCache {
    pub(super) fn new(head_dim: usize) -> CoreResult<Self> {
        Ok(Self {
            head_dim,
            packed_row: head_dim / 2,
            scale_row: head_dim.div_ceil(16),
            len: 0,
            cap: 0,
            packed: Ds41WeightBuf::alloc_zeroed(0)?,
            scales: Ds41WeightBuf::alloc_zeroed(0)?,
        })
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * (self.packed_row + self.scale_row)
    }

    pub(crate) fn truncate_to(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    pub(super) fn ensure_cap(&mut self, min_slots: usize) -> CoreResult<()> {
        if min_slots <= self.cap {
            return Ok(());
        }
        let new_cap = min_slots.next_power_of_two().max(256);
        let mut new_packed = Ds41WeightBuf::alloc_zeroed(new_cap * self.packed_row)?;
        let mut new_scales = Ds41WeightBuf::alloc_zeroed(new_cap * self.scale_row)?;
        if self.len > 0 {
            let p_bytes = self.len * self.packed_row;
            let s_bytes = self.len * self.scale_row;
            new_packed.as_bytes_mut()[..p_bytes]
                .copy_from_slice(&self.packed.as_bytes()[..p_bytes]);
            new_scales.as_bytes_mut()[..s_bytes]
                .copy_from_slice(&self.scales.as_bytes()[..s_bytes]);
        }
        self.packed = new_packed;
        self.scales = new_scales;
        self.cap = new_cap;
        Ok(())
    }

    pub(super) fn set_from_f32(&mut self, slot_idx: usize, x: &[f32]) -> CoreResult<()> {
        const FP4_MAX: f32 = 6.0;
        const FLOOR: f32 = 6.0 * (1.0 / 512.0);
        self.ensure_cap(slot_idx + 1)?;
        if slot_idx >= self.len {
            self.len = slot_idx + 1;
        }
        let p_dst = &mut self.packed.as_bytes_mut()
            [slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_dst = &mut self.scales.as_bytes_mut()
            [slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, chunk) in x.chunks(16).enumerate() {
            let amax = chunk
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                .max(FLOOR);
            let s_fp8 = f32_to_fp8_e4m3_rne(amax / FP4_MAX, true);
            s_dst[blk] = s_fp8;
            let scale = fp8_e4m3_to_f32(s_fp8);
            let inv_s = 1.0 / scale;
            let p_base = blk * 8;
            for j in 0..(chunk.len() / 2) {
                let c0 = (chunk[2 * j] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let c1 = (chunk[2 * j + 1] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let n0 = f32_to_fp4_e2m1_rne(c0).unwrap_or(0) & 0x0F;
                let n1 = f32_to_fp4_e2m1_rne(c1).unwrap_or(0) & 0x0F;
                p_dst[p_base + j] = n0 | (n1 << 4);
            }
        }
        Ok(())
    }

    pub(super) fn dequant_slot_into(&self, slot_idx: usize, dst: &mut [f32]) {
        let p_src =
            &self.packed.as_bytes()[slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_src =
            &self.scales.as_bytes()[slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, &s_fp8) in s_src.iter().enumerate() {
            let scale = fp8_e4m3_to_f32(s_fp8);
            let p_base = blk * 8;
            let d_base = blk * 16;
            let pairs = ((self.head_dim - d_base).min(16)) / 2;
            for j in 0..pairs {
                let byte = p_src[p_base + j];
                dst[d_base + 2 * j] = bf16_round(FP4_LUT_F32[(byte & 0x0F) as usize] * scale);
                dst[d_base + 2 * j + 1] =
                    bf16_round(FP4_LUT_F32[((byte >> 4) & 0x0F) as usize] * scale);
            }
        }
    }
}

/// Native packed `FP4 E2M1 + UE8M0(G=32)` Indexer K cache stored directly in UMA [`Ds41WeightBuf`]
/// (`68 B/slot` for `ihd=128`, **`178 MB` total across all 4 KV source layers at full 1M context**)
/// for zero-copy Metal GPU Indexer scoring (`tv_ds41_indexer_score_fp4`).
pub(crate) struct PackedIndexKCache {
    pub(super) ihd: usize,
    pub(super) packed_row: usize,
    pub(super) scale_row: usize,
    pub(super) len: usize,
    pub(super) cap: usize,
    pub(super) packed: Ds41WeightBuf,
    pub(super) scales: Ds41WeightBuf,
}

impl PackedIndexKCache {
    pub(super) fn new(ihd: usize) -> CoreResult<Self> {
        Ok(Self {
            ihd,
            packed_row: ihd / 2,
            scale_row: ihd.div_ceil(32),
            len: 0,
            cap: 0,
            packed: Ds41WeightBuf::alloc_zeroed(0)?,
            scales: Ds41WeightBuf::alloc_zeroed(0)?,
        })
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * (self.packed_row + self.scale_row)
    }

    pub(crate) fn truncate_to(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    pub(super) fn ensure_cap(&mut self, min_slots: usize) -> CoreResult<()> {
        if min_slots <= self.cap {
            return Ok(());
        }
        let new_cap = min_slots.next_power_of_two().max(256);
        let mut new_packed = Ds41WeightBuf::alloc_zeroed(new_cap * self.packed_row)?;
        let mut new_scales = Ds41WeightBuf::alloc_zeroed(new_cap * self.scale_row)?;
        if self.len > 0 {
            let p_bytes = self.len * self.packed_row;
            let s_bytes = self.len * self.scale_row;
            new_packed.as_bytes_mut()[..p_bytes]
                .copy_from_slice(&self.packed.as_bytes()[..p_bytes]);
            new_scales.as_bytes_mut()[..s_bytes]
                .copy_from_slice(&self.scales.as_bytes()[..s_bytes]);
        }
        self.packed = new_packed;
        self.scales = new_scales;
        self.cap = new_cap;
        Ok(())
    }

    pub(super) fn set_from_f32(&mut self, slot_idx: usize, x: &[f32]) -> CoreResult<()> {
        const FP4_MAX: f32 = 6.0;
        const FP4_MAX_INV: f32 = 1.0 / 6.0;
        let floor = 6.0_f32 * f32::from_bits(1_u32 << 23);
        self.ensure_cap(slot_idx + 1)?;
        if slot_idx >= self.len {
            self.len = slot_idx + 1;
        }
        let p_dst = &mut self.packed.as_bytes_mut()
            [slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_dst = &mut self.scales.as_bytes_mut()
            [slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, chunk) in x.chunks(32).enumerate() {
            let amax = chunk
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                .max(floor);
            let exp = fast_log2_ceil(amax * FP4_MAX_INV);
            let s_u8 = (exp + 127).clamp(0, 254) as u8;
            s_dst[blk] = s_u8;
            let scale = ue8m0_to_f32(s_u8);
            let inv_s = 1.0 / scale;
            let p_base = blk * 16;
            for j in 0..(chunk.len() / 2) {
                let c0 = (chunk[2 * j] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let c1 = (chunk[2 * j + 1] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let n0 = f32_to_fp4_e2m1_rne(c0).unwrap_or(0) & 0x0F;
                let n1 = f32_to_fp4_e2m1_rne(c1).unwrap_or(0) & 0x0F;
                p_dst[p_base + j] = n0 | (n1 << 4);
            }
        }
        Ok(())
    }

    pub(super) fn score_cpu(
        &self,
        q: &[f32],
        w_proj: &[f32],
        avail_k: usize,
        q_comp_len: usize,
        n_ih: usize,
    ) -> Vec<f32> {
        let mut scores = vec![f32::NEG_INFINITY; avail_k];
        let active = avail_k.min(q_comp_len);
        if active == 0 {
            return scores;
        }
        let p_all = self.packed.as_bytes();
        let s_all = self.scales.as_bytes();
        let packed_row = self.packed_row;
        let scale_row = self.scale_row;
        let ihd = self.ihd;

        let score_range = |start: usize, out_slice: &mut [f32]| {
            let mut k_tmp = vec![0.0_f32; ihd];
            for (rel, dst) in out_slice.iter_mut().enumerate() {
                let j = start + rel;
                let kp = &p_all[j * packed_row..(j + 1) * packed_row];
                let ks = &s_all[j * scale_row..(j + 1) * scale_row];
                for (blk, &s_u8) in ks.iter().enumerate() {
                    let sc = ue8m0_to_f32(s_u8);
                    let p0 = blk * 16;
                    let d0 = blk * 32;
                    let pairs = ((ihd - d0).min(32)) / 2;
                    for p in 0..pairs {
                        let b = kp[p0 + p];
                        k_tmp[d0 + 2 * p] = bf16_round(FP4_LUT_F32[(b & 0x0F) as usize] * sc);
                        k_tmp[d0 + 2 * p + 1] =
                            bf16_round(FP4_LUT_F32[((b >> 4) & 0x0F) as usize] * sc);
                    }
                }
                let mut sum = 0.0_f32;
                for h in 0..n_ih {
                    let q_h = &q[h * ihd..(h + 1) * ihd];
                    let mut dot = 0.0_f32;
                    for d in 0..ihd {
                        dot += q_h[d] * k_tmp[d];
                    }
                    sum += dot.max(0.0) * w_proj[h];
                }
                *dst = sum;
            }
        };

        if active >= 512 {
            let n_threads = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .min(16);
            let chunk = active.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t, sc_chunk) in scores[..active].chunks_mut(chunk).enumerate() {
                    let start = t * chunk;
                    s.spawn(move || score_range(start, sc_chunk));
                }
            });
        } else {
            score_range(0, &mut scores[..active]);
        }
        scores
    }
}

/// O(1) rollback snapshot covering ONLY the `<= M` (`<= 8`) mutated sliding-window KV slots,
/// partial compressor states, and rolling Engram hash state (`< 650 KB` even at 1M context!).
pub struct Ds41SessionRollback {
    pub(super) start_pos: usize,
    pub(super) max_tokens: usize,
    pub(super) win_size: usize,
    pub(super) head_dim: usize,
    pub(super) saved_window_slots: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    pub(super) initial_comp_states: BTreeMap<usize, CompressorState>,
    pub(super) initial_engram_state: NgramHashState,
    pub(super) initial_compress_lens: BTreeMap<usize, usize>,
    pub(super) initial_index_lens: BTreeMap<usize, usize>,
}

/// Turn-level O(1) rollback checkpoint for full-duplex realtime sessions that run inner
/// DSpark + `verify_draft_block` (`M = 6`) cycles while remaining interruptible at ANY token
/// boundary inside the turn without clobbering `step_comp_recorder` / `step_engram_recorder`.
pub struct Ds41TurnRollback {
    pub(super) start_pos: usize,
    pub(super) max_tokens: usize,
    pub(super) head_dim: usize,
    pub(super) saved_window_slots: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    /// Chronological per-step pre-write undo log (`D02`): survives arbitrary sliding-window
    /// wrap-around (`W-1`, `W`, `W+1`, `2W`, ...) by restoring every overwritten slot in reverse.
    pub(super) per_step_window_undo: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    pub(super) initial_comp_states: BTreeMap<usize, CompressorState>,
    pub(super) initial_engram_state: NgramHashState,
    pub(super) initial_compress_lens: BTreeMap<usize, usize>,
    pub(super) initial_index_lens: BTreeMap<usize, usize>,
    pub(super) per_step_comp: Vec<BTreeMap<usize, CompressorState>>,
    pub(super) per_step_engram: Vec<NgramHashState>,
}

/// Dynamic session KV & Engram hash cache supporting arbitrary sequence lengths up to 1M tokens.
/// All three caches (`window_kv`, `compress_kv` `288 B/slot`, `index_k` `68 B/slot`) live directly
/// in UMA [`Ds41WeightBuf`] (`MTLBuffer`) for zero-copy GPU Sparse Attention & GPU Indexer!
pub struct Ds41SessionState {
    /// Per-layer ring buffer flat `[window_size * head_dim]` FP32 in UMA `MTLBuffer`.
    pub(super) window_kv: BTreeMap<usize, Ds41WeightBuf>,
    /// Per `kv_source_layer` native packed FP4+E4M3 compressed KV (`288 B/slot` for `hd=512`).
    pub(super) compress_kv: BTreeMap<usize, PackedCompressKvCache>,
    /// Per `kv_source_layer` native packed FP4+UE8M0 Indexer K in UMA buffer (`68 B/slot`).
    pub(super) index_k: BTreeMap<usize, PackedIndexKCache>,
    /// Per `kv_source_layer` partial-group compressor buffer (`ratio > 1`).
    pub(super) comp_states: BTreeMap<usize, CompressorState>,
    /// Engram rolling n-gram state.
    pub(super) engram_state: NgramHashState,
    /// Per-step compressor state snapshots recorded ONLY while a verify snapshot is armed.
    pub(super) step_comp_recorder: Option<BTreeMap<usize, Vec<CompressorState>>>,
    /// Per-step Engram state snapshots recorded ONLY while a verify snapshot is armed.
    pub(super) step_engram_recorder: Option<Vec<NgramHashState>>,
    /// Kept prefix of per-step compressor states from the most recent `rollback_to` commit.
    pub(super) last_verify_comp_steps: BTreeMap<usize, Vec<CompressorState>>,
    /// Kept prefix of per-step Engram states from the most recent `rollback_to` commit.
    pub(super) last_verify_engram_steps: Vec<NgramHashState>,
}

impl Ds41SessionState {
    pub(super) fn new(cfg: &Ds41RealConfig, tok: &Ds41RuntimeTokenizer) -> Self {
        let mut window_kv = BTreeMap::new();
        let win_bytes = cfg.sliding_window * cfg.head_dim * 4;
        for lid in 0..cfg.num_hidden_layers {
            if let Ok(buf) = Ds41WeightBuf::alloc_zeroed(win_bytes) {
                window_kv.insert(lid, buf);
            }
        }
        let mut compress_kv = BTreeMap::new();
        let mut index_k = BTreeMap::new();
        let mut comp_states = BTreeMap::new();
        for &lid in &cfg.kv_source_layers {
            if let Ok(ck) = PackedCompressKvCache::new(cfg.head_dim) {
                compress_kv.insert(lid, ck);
            }
            if let Ok(ik) = PackedIndexKCache::new(cfg.index_head_dim) {
                index_k.insert(lid, ik);
            }
            let r = cfg.compress_ratio_for(lid);
            if r > 1 {
                comp_states.insert(lid, CompressorState::new(r, cfg.head_dim));
            }
        }
        let comp_pad = tok
            .engram_compressed_map()
            .get(cfg.engram_pad_token_id as usize)
            .copied()
            .unwrap_or(0);
        Self {
            window_kv,
            compress_kv,
            index_k,
            comp_states,
            engram_state: NgramHashState::new(comp_pad),
            step_comp_recorder: None,
            step_engram_recorder: None,
            last_verify_comp_steps: BTreeMap::new(),
            last_verify_engram_steps: Vec::new(),
        }
    }

    /// Captures an O(1) rollback snapshot (`< 650 KB` even at 1M context) prior to verifying
    /// `max_tokens` (`<= 8`) speculative draft tokens starting at `start_pos`.
    pub fn snapshot_for_verify(
        &mut self,
        start_pos: usize,
        max_tokens: usize,
        cfg: &Ds41RealConfig,
    ) -> Ds41SessionRollback {
        let win = cfg.sliding_window.max(1);
        let hd = cfg.head_dim;
        let mut saved_window_slots = BTreeMap::new();
        for (&lid, buf) in &self.window_kv {
            let slice = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(max_tokens);
            for t in 0..max_tokens {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= slice.len() {
                    entries.push((slot, slice[off..off + hd].to_vec()));
                } else {
                    entries.push((slot, vec![0.0_f32; hd]));
                }
            }
            saved_window_slots.insert(lid, entries);
        }
        let initial_compress_lens = self
            .compress_kv
            .iter()
            .map(|(&lid, c)| (lid, c.len()))
            .collect();
        let initial_index_lens = self
            .index_k
            .iter()
            .map(|(&lid, k)| (lid, k.len()))
            .collect();
        self.step_comp_recorder = Some(BTreeMap::new());
        self.step_engram_recorder = Some(Vec::with_capacity(max_tokens));
        Ds41SessionRollback {
            start_pos,
            max_tokens,
            win_size: win,
            head_dim: hd,
            saved_window_slots,
            initial_comp_states: self.comp_states.clone(),
            initial_engram_state: self.engram_state,
            initial_compress_lens,
            initial_index_lens,
        }
    }

    /// Atomically rolls back ONLY the rejected suffix `[accepted .. snap.max_tokens)` in O(1)
    /// time (zero 1M KV copying; bit-identical to never having executed the rejected tokens).
    pub fn rollback_to(
        &mut self,
        snap: Ds41SessionRollback,
        accepted: usize,
        cfg: &Ds41RealConfig,
    ) {
        let recorded_comp = self.step_comp_recorder.take().unwrap_or_default();
        let recorded_eng = self.step_engram_recorder.take().unwrap_or_default();
        let keep = accepted.min(snap.max_tokens);
        let hd = snap.head_dim;

        // 1. Restore ONLY the rejected sliding-window ring slots `(start_pos + t) % win` in reverse order.
        if keep < snap.max_tokens {
            for (lid, entries) in &snap.saved_window_slots {
                if let Some(buf) = self.window_kv.get_mut(lid) {
                    let dst = buf.as_f32_slice_mut();
                    for t in (keep..snap.max_tokens).rev() {
                        if let Some((slot, saved)) = entries.get(t) {
                            let off = slot * hd;
                            if off + hd <= dst.len() && saved.len() == hd {
                                dst[off..off + hd].copy_from_slice(saved);
                            }
                        }
                    }
                }
            }
        }

        // 2. Truncate compressed KV and Indexer K caches in O(1) back to `(start_pos + keep) / ratio`.
        let new_end = snap.start_pos + keep;
        for (&lid, cache) in &mut self.compress_kv {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                snap.initial_compress_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }
        for (&lid, cache) in &mut self.index_k {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                snap.initial_index_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }

        // 3. Restore exact partial-group compressor state for `ratio > 1`.
        if keep == 0 {
            self.comp_states = snap.initial_comp_states;
        } else {
            for (lid, init_cs) in snap.initial_comp_states {
                if let Some(hist) = recorded_comp.get(&lid)
                    && let Some(exact) = hist.get(keep - 1)
                {
                    self.comp_states.insert(lid, exact.clone());
                } else {
                    self.comp_states.insert(lid, init_cs);
                }
            }
        }

        // 4. Restore exact Engram rolling n-gram state.
        if keep == 0 {
            self.engram_state = snap.initial_engram_state;
        } else if let Some(exact_eng) = recorded_eng.get(keep - 1) {
            self.engram_state = *exact_eng;
        } else {
            self.engram_state = snap.initial_engram_state;
        }
        // Preserve kept per-step states so an outer turn-level rollback checkpoint can replay
        // arbitrary mid-block truncation boundaries without conflicting with inner verify cycles.
        self.last_verify_comp_steps = recorded_comp
            .into_iter()
            .map(|(lid, mut v)| {
                v.truncate(keep);
                (lid, v)
            })
            .collect();
        self.last_verify_engram_steps = recorded_eng.into_iter().take(keep).collect();
        let _ = snap.win_size;
    }

    /// Captures a turn-level O(1) rollback checkpoint without touching inner verify recorders.
    #[must_use]
    pub fn begin_turn_rollback(
        &self,
        start_pos: usize,
        max_tokens: usize,
        cfg: &Ds41RealConfig,
    ) -> Ds41TurnRollback {
        let win = cfg.sliding_window.max(1);
        let cap = max_tokens.min(win);
        let hd = cfg.head_dim;
        let mut saved_window_slots = BTreeMap::new();
        for (&lid, buf) in &self.window_kv {
            let slice = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(cap);
            for t in 0..cap {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= slice.len() {
                    entries.push((slot, slice[off..off + hd].to_vec()));
                } else {
                    entries.push((slot, vec![0.0_f32; hd]));
                }
            }
            saved_window_slots.insert(lid, entries);
        }
        let initial_compress_lens = self
            .compress_kv
            .iter()
            .map(|(&lid, c)| (lid, c.len()))
            .collect();
        let initial_index_lens = self
            .index_k
            .iter()
            .map(|(&lid, k)| (lid, k.len()))
            .collect();
        let mut per_step_window_undo = BTreeMap::new();
        for &lid in self.window_kv.keys() {
            per_step_window_undo.insert(lid, Vec::with_capacity(max_tokens));
        }
        Ds41TurnRollback {
            start_pos,
            max_tokens: cap,
            head_dim: hd,
            saved_window_slots,
            per_step_window_undo,
            initial_comp_states: self.comp_states.clone(),
            initial_engram_state: self.engram_state,
            initial_compress_lens,
            initial_index_lens,
            per_step_comp: Vec::with_capacity(max_tokens),
            per_step_engram: Vec::with_capacity(max_tokens),
        }
    }

    /// Snapshots the current `window_kv` slot contents for `start_pos .. start_pos + count`
    /// BEFORE they are overwritten so wrap-around rollback (`D02`) is bit-exact at any length.
    #[must_use]
    pub fn capture_window_slots(
        &self,
        start_pos: usize,
        count: usize,
        cfg: &Ds41RealConfig,
    ) -> BTreeMap<usize, Vec<(usize, Vec<f32>)>> {
        let win = cfg.sliding_window.max(1);
        let hd = cfg.head_dim;
        let mut out = BTreeMap::new();
        for (&lid, buf) in &self.window_kv {
            let slice = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(count);
            for t in 0..count {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= slice.len() {
                    entries.push((slot, slice[off..off + hd].to_vec()));
                } else {
                    entries.push((slot, vec![0.0_f32; hd]));
                }
            }
            out.insert(lid, entries);
        }
        out
    }

    /// Appends the first `keep` pre-write slot snapshots into the turn's chronological undo stack.
    pub fn record_turn_window_undo(
        &self,
        rb: &mut Ds41TurnRollback,
        pre_step_slots: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
        keep: usize,
    ) {
        for (lid, entries) in pre_step_slots {
            rb.per_step_window_undo
                .entry(lid)
                .or_default()
                .extend(entries.into_iter().take(keep));
        }
    }

    /// Records the committed per-step compressor + Engram state after one M=1 decode token.
    pub fn record_turn_single_step(&self, rb: &mut Ds41TurnRollback) {
        rb.per_step_comp.push(self.comp_states.clone());
        rb.per_step_engram.push(self.engram_state);
    }

    /// Records the `keep` committed per-step states produced by the most recent `verify_draft_block`.
    pub fn record_turn_verify_steps(&self, rb: &mut Ds41TurnRollback, keep: usize) {
        for k in 0..keep {
            let mut cs = BTreeMap::new();
            for (&lid, cur) in &self.comp_states {
                let snap_c = self
                    .last_verify_comp_steps
                    .get(&lid)
                    .and_then(|v| v.get(k))
                    .cloned()
                    .unwrap_or_else(|| cur.clone());
                cs.insert(lid, snap_c);
            }
            let eng = self
                .last_verify_engram_steps
                .get(k)
                .copied()
                .unwrap_or(self.engram_state);
            rb.per_step_comp.push(cs);
            rb.per_step_engram.push(eng);
        }
    }

    /// Atomically rolls back a realtime turn to `rb.start_pos + keep` in O(1) time.
    pub fn rollback_turn(&mut self, rb: Ds41TurnRollback, keep: usize, cfg: &Ds41RealConfig) {
        let hd = rb.head_dim;
        let has_per_step_undo = rb.per_step_window_undo.values().any(|v| !v.is_empty());

        if has_per_step_undo {
            let written = rb.per_step_engram.len();
            let kept_clamped = keep.min(written);
            if kept_clamped < written {
                for (lid, entries) in &rb.per_step_window_undo {
                    if let Some(buf) = self.window_kv.get_mut(lid) {
                        let dst = buf.as_f32_slice_mut();
                        for t in (kept_clamped..written).rev() {
                            if let Some((slot, saved)) = entries.get(t) {
                                let off = slot * hd;
                                if off + hd <= dst.len() && saved.len() == hd {
                                    dst[off..off + hd].copy_from_slice(saved);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let written = rb.per_step_engram.len().min(rb.max_tokens);
            let kept_clamped = keep.min(written);
            if kept_clamped < written {
                for (lid, entries) in &rb.saved_window_slots {
                    if let Some(buf) = self.window_kv.get_mut(lid) {
                        let dst = buf.as_f32_slice_mut();
                        for t in (kept_clamped..written).rev() {
                            if let Some((slot, saved)) = entries.get(t) {
                                let off = slot * hd;
                                if off + hd <= dst.len() && saved.len() == hd {
                                    dst[off..off + hd].copy_from_slice(saved);
                                }
                            }
                        }
                    }
                }
            }
        }

        let new_end = rb.start_pos + keep;
        for (&lid, cache) in &mut self.compress_kv {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                rb.initial_compress_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }
        for (&lid, cache) in &mut self.index_k {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                rb.initial_index_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }

        if keep == 0 {
            self.comp_states = rb.initial_comp_states;
            self.engram_state = rb.initial_engram_state;
        } else {
            if let Some(exact_comp) = rb.per_step_comp.get(keep - 1) {
                self.comp_states = exact_comp.clone();
            } else {
                self.comp_states = rb.initial_comp_states;
            }
            if let Some(&exact_eng) = rb.per_step_engram.get(keep - 1) {
                self.engram_state = exact_eng;
            } else {
                self.engram_state = rb.initial_engram_state;
            }
        }
    }

    pub(super) fn ensure_window_kv(
        &mut self,
        layer_id: usize,
        win_bytes: usize,
    ) -> CoreResult<&mut Ds41WeightBuf> {
        if let std::collections::btree_map::Entry::Vacant(e) = self.window_kv.entry(layer_id) {
            e.insert(Ds41WeightBuf::alloc_zeroed(win_bytes)?);
        }
        self.window_kv.get_mut(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41SessionState::ensure_window_kv",
                "window_kv entry missing",
            )
        })
    }

    /// Returns total live byte footprint of SWA KV + packed FP4 compressed KV + packed FP4 Indexer K.
    #[must_use]
    pub fn kv_and_indexer_bytes(&self) -> usize {
        let win_b: usize = self.window_kv.values().map(Ds41WeightBuf::len).sum();
        let comp_b: usize = self
            .compress_kv
            .values()
            .map(PackedCompressKvCache::byte_len)
            .sum();
        let idx_b: usize = self.index_k.values().map(PackedIndexKCache::byte_len).sum();
        win_b + comp_b + idx_b
    }

    /// Captures a repeatable, non-consuming deep snapshot of all backbone KV, compressor partial
    /// group buffers, Indexer K caches, and Engram n-gram rolling hash state (`U07`).
    #[must_use]
    pub fn capture_repeatable_snapshot(&self) -> Ds41SessionFullSnapshot {
        let window_kv_bytes = self
            .window_kv
            .iter()
            .map(|(&lid, buf)| (lid, buf.as_bytes().to_vec()))
            .collect();
        let compress_kv_bytes = self
            .compress_kv
            .iter()
            .map(|(&lid, c)| {
                let p_len = c.len * c.packed_row;
                let s_len = c.len * c.scale_row;
                (
                    lid,
                    PackedCacheSnap {
                        len: c.len,
                        packed: c.packed.as_bytes()[..p_len].to_vec(),
                        scales: c.scales.as_bytes()[..s_len].to_vec(),
                    },
                )
            })
            .collect();
        let index_k_bytes = self
            .index_k
            .iter()
            .map(|(&lid, k)| {
                let p_len = k.len * k.packed_row;
                let s_len = k.len * k.scale_row;
                (
                    lid,
                    PackedCacheSnap {
                        len: k.len,
                        packed: k.packed.as_bytes()[..p_len].to_vec(),
                        scales: k.scales.as_bytes()[..s_len].to_vec(),
                    },
                )
            })
            .collect();
        Ds41SessionFullSnapshot {
            window_kv_bytes,
            compress_kv_bytes,
            index_k_bytes,
            comp_states: self.comp_states.clone(),
            engram_state: self.engram_state,
        }
    }

    /// Restores all backbone KV, compressor, Indexer, and Engram state from `snap` without
    /// consuming `snap` so `A/B/B/A` trials share an exact identical prefix (`U07`).
    pub fn restore_from_snapshot(&mut self, snap: &Ds41SessionFullSnapshot) -> CoreResult<()> {
        for (&lid, bytes) in &snap.window_kv_bytes {
            let buf = self.ensure_window_kv(lid, bytes.len())?;
            if buf.len() != bytes.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "Ds41SessionState::restore_from_snapshot",
                    "window_kv byte length mismatch",
                ));
            }
            buf.as_bytes_mut().copy_from_slice(bytes);
        }
        for (&lid, cs) in &snap.compress_kv_bytes {
            let dst = self.compress_kv.get_mut(&lid).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "Ds41SessionState::restore_from_snapshot",
                    "missing compress_kv layer during restore",
                )
            })?;
            dst.ensure_cap(cs.len)?;
            dst.len = cs.len;
            if !cs.packed.is_empty() {
                dst.packed.as_bytes_mut()[..cs.packed.len()].copy_from_slice(&cs.packed);
            }
            if !cs.scales.is_empty() {
                dst.scales.as_bytes_mut()[..cs.scales.len()].copy_from_slice(&cs.scales);
            }
        }
        for (&lid, ks) in &snap.index_k_bytes {
            let dst = self.index_k.get_mut(&lid).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "Ds41SessionState::restore_from_snapshot",
                    "missing index_k layer during restore",
                )
            })?;
            dst.ensure_cap(ks.len)?;
            dst.len = ks.len;
            if !ks.packed.is_empty() {
                dst.packed.as_bytes_mut()[..ks.packed.len()].copy_from_slice(&ks.packed);
            }
            if !ks.scales.is_empty() {
                dst.scales.as_bytes_mut()[..ks.scales.len()].copy_from_slice(&ks.scales);
            }
        }
        self.comp_states = snap.comp_states.clone();
        self.engram_state = snap.engram_state;
        self.step_comp_recorder = None;
        self.step_engram_recorder = None;
        self.last_verify_comp_steps.clear();
        self.last_verify_engram_steps.clear();
        Ok(())
    }
}

/// Packed FP4 cache snapshot for repeatable prefix restore (`U07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedCacheSnap {
    pub len: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<u8>,
}

/// Repeatable, non-consuming snapshot of full backbone [`Ds41SessionState`] (`U07`).
#[derive(Clone, Debug)]
pub struct Ds41SessionFullSnapshot {
    pub(super) window_kv_bytes: BTreeMap<usize, Vec<u8>>,
    pub(super) compress_kv_bytes: BTreeMap<usize, PackedCacheSnap>,
    pub(super) index_k_bytes: BTreeMap<usize, PackedCacheSnap>,
    pub(super) comp_states: BTreeMap<usize, CompressorState>,
    pub(super) engram_state: NgramHashState,
}

/// Transient cross-layer shared attention slots matching `SharedAttentionRuntime` in `model.py`.
#[derive(Default)]
pub(super) struct SharedAttnFrame {
    pub(super) active_kv_source: Option<usize>,
    pub(super) topk_idxs: Vec<Vec<i32>>,
    pub(super) candidates: Vec<Vec<bool>>,
}
