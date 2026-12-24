//! Device KV indexing (`SWA-1024` modulo ring + `1M` paged global slots), 8-axis epoch cache
//! isolation, O(1)-global-KV cancellation rollback checkpoints, and capability-vs-execution
//! `1,048,576`-token verification proofs (`D13`, `F13`, `F14`).

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, PageId};
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower};

use crate::inkling2_fused_decode::{CausalShortConvBuf, Inkling2CausalDecodeSession};
use crate::inkling2_native_bridge::INKLING2_CONTEXT_BASELINE_1M;

/// Default physical token capacity per paged global KV block (`256` tokens/page -> `4,096` pages at `1M`).
pub const ROCM_GLOBAL_KV_PAGE_TOKENS: usize = 256;

/// 8-axis + `(depth, generation)` cache epoch key isolating Zone-A, L1 in-memory, and L2 SSD KV
/// snapshots across model, tokenizer, JEV head, adapter, quant codec, device layout, tenant
/// isolation domain, writeback mode/alpha, loop depth, and hot-swap generation (`D13` / `J19`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FusedCacheEpochKey {
    pub payload_sha256: String,
    pub tokenizer_sha256: String,
    pub head_sha256: String,
    pub adapter_sha256: String,
    pub quant_codec: String,
    pub device_layout_tag: String,
    pub tenant_domain: u64,
    pub writeback_tag: String,
    pub depth: usize,
    pub generation: u64,
}

impl FusedCacheEpochKey {
    /// Computes a collision-resistant canonical SHA-256 hex digest binding all 8 axes + `(depth, generation)`.
    #[must_use]
    pub fn epoch_fingerprint(&self) -> String {
        let mut h = Sha256Stream::new();
        h.update(b"tv.inkling2.kv_epoch.v2\0");
        for field in [
            self.payload_sha256.as_str(),
            self.tokenizer_sha256.as_str(),
            self.head_sha256.as_str(),
            self.adapter_sha256.as_str(),
            self.quant_codec.as_str(),
            self.device_layout_tag.as_str(),
            self.writeback_tag.as_str(),
        ] {
            h.update(&(field.len() as u64).to_le_bytes());
            h.update(field.as_bytes());
            h.update(&[0]);
        }
        h.update(&self.tenant_domain.to_le_bytes());
        h.update(&(self.depth as u64).to_le_bytes());
        h.update(&self.generation.to_le_bytes());
        hex_lower(&h.finalize())
    }

    /// Derives a collision-resistant non-zero [`IsolationDomainId`] for L2 SSD KV persistence that
    /// isolates across all 8 epoch axes, `(depth, generation)`, caller `domain`, and `context_digest`.
    #[must_use]
    pub fn ssd_isolation_domain(
        &self,
        domain: IsolationDomainId,
        context_digest: &str,
    ) -> IsolationDomainId {
        let mut h = Sha256Stream::new();
        h.update(b"tv.inkling2.ssd_domain.v2\0");
        h.update(&domain.raw().to_le_bytes());
        h.update(&(context_digest.len() as u64).to_le_bytes());
        h.update(context_digest.as_bytes());
        h.update(self.epoch_fingerprint().as_bytes());
        let dig = h.finalize();
        let mut raw = u64::from_le_bytes([
            dig[0], dig[1], dig[2], dig[3], dig[4], dig[5], dig[6], dig[7],
        ]);
        if raw == 0 {
            raw = 1;
        }
        let nz = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN);
        IsolationDomainId::private_tenant(nz)
    }
}

/// Modulo ring-buffer indexer for `SWA` (`sliding_window_size = 1024`) GPU KV slots (`F13` / `D13`).
///
/// Maps `(abs_pos)` onto `ring_slot = abs_pos % window_size` in O(1) without front-draining or
/// shifting device memory on token steps past `1024`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwaRingIndex {
    window_size: usize,
    total_appended: usize,
}

impl SwaRingIndex {
    pub fn new(window_size: usize) -> CoreResult<Self> {
        if window_size == 0 {
            return Err(CoreError::Config("SWA ring window_size must be >= 1"));
        }
        Ok(Self {
            window_size,
            total_appended: 0,
        })
    }

    #[must_use]
    pub const fn window_size(&self) -> usize {
        self.window_size
    }

    #[must_use]
    pub const fn total_appended(&self) -> usize {
        self.total_appended
    }

    /// Number of valid tokens currently resident in `[0..window_size)`.
    #[must_use]
    pub fn valid_len(&self) -> usize {
        self.total_appended.min(self.window_size)
    }

    /// Oldest absolute sequence position still resident in the ring.
    #[must_use]
    pub const fn oldest_abs_pos(&self) -> usize {
        self.total_appended.saturating_sub(self.window_size)
    }

    /// Maps `abs_pos` onto its physical ring slot `[0..window_size)` and advances `total_appended`.
    pub fn push_next(&mut self) -> (usize, usize) {
        let abs_pos = self.total_appended;
        let ring_slot = abs_pos % self.window_size;
        self.total_appended = self.total_appended.saturating_add(1);
        (abs_pos, ring_slot)
    }

    /// Resolves `(kv_head, abs_pos)` to a physical element offset inside `[window_size, n_kv_heads, head_dim]`,
    /// returning `None` if `abs_pos` has already been evicted by the sliding window or is in the future.
    #[must_use]
    pub fn resolve_elem_offset(
        &self,
        abs_pos: usize,
        kv_head: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Option<usize> {
        if abs_pos >= self.total_appended
            || abs_pos < self.oldest_abs_pos()
            || kv_head >= n_kv_heads
        {
            return None;
        }
        let ring_slot = abs_pos % self.window_size;
        let kv_dim = n_kv_heads.checked_mul(head_dim)?;
        let base = ring_slot.checked_mul(kv_dim)?;
        let head_off = kv_head.checked_mul(head_dim)?;
        base.checked_add(head_off)
    }

    /// Rolls `total_appended` back to `committed_total` on request cancellation.
    pub fn rollback_to(&mut self, committed_total: usize) -> CoreResult<()> {
        if committed_total > self.total_appended {
            return Err(CoreError::InvalidLayout(
                "SWA ring rollback target exceeds total_appended",
            ));
        }
        // Rollback is lossless as long as uncommitted tokens did not overwrite >= window_size history,
        // or when rolling back to 0.
        if committed_total > 0
            && self.total_appended.saturating_sub(committed_total) > 0
            && self.total_appended > self.window_size
            && committed_total < self.oldest_abs_pos()
        {
            return Err(CoreError::InvalidLayout(
                "SWA ring rollback exceeded ring retention window",
            ));
        }
        self.total_appended = committed_total;
        Ok(())
    }
}

/// Non-contiguous block page-table indexer for the `8` effective `1M`-context global KV slots (`D13`).
///
/// Separates `(effective_global_slot, kv_head, abs_pos)` from physical [`PageId`] blocks so `1M`
/// sequences allocate incremental `256`-token pages without monolithic reallocation copies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalPagedKvIndex {
    page_tokens: usize,
    max_context_tokens: usize,
    /// Per-global-slot (`0..8`) logical-page -> physical `PageId` table.
    slot_page_tables: Vec<Vec<PageId>>,
    committed_tokens: usize,
    next_free_page_id: u32,
}

impl GlobalPagedKvIndex {
    pub fn new(
        num_global_slots: usize,
        page_tokens: usize,
        max_context_tokens: usize,
    ) -> CoreResult<Self> {
        if num_global_slots == 0 || page_tokens == 0 || max_context_tokens == 0 {
            return Err(CoreError::Config(
                "GlobalPagedKvIndex requires non-zero slots, page_tokens, and max_context_tokens",
            ));
        }
        Ok(Self {
            page_tokens,
            max_context_tokens,
            slot_page_tables: vec![Vec::new(); num_global_slots],
            committed_tokens: 0,
            next_free_page_id: 0,
        })
    }

    #[must_use]
    pub const fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    #[must_use]
    pub const fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    #[must_use]
    pub fn allocated_physical_pages(&self) -> usize {
        self.slot_page_tables.iter().map(Vec::len).sum()
    }

    /// Reserves physical pages across all global slots up to `new_total_tokens` (checked against `max_context_tokens`).
    pub fn reserve_up_to(&mut self, new_total_tokens: usize) -> CoreResult<()> {
        if new_total_tokens > self.max_context_tokens {
            return Err(CoreError::ResourceExhausted(
                "GlobalPagedKvIndex reserve_up_to exceeds max_context_tokens",
            ));
        }
        let needed_pages = new_total_tokens.div_ceil(self.page_tokens);
        for tbl in &mut self.slot_page_tables {
            while tbl.len() < needed_pages {
                let pid = PageId(self.next_free_page_id);
                self.next_free_page_id =
                    self.next_free_page_id
                        .checked_add(1)
                        .ok_or(CoreError::ResourceExhausted(
                            "GlobalPagedKvIndex physical PageId u32 overflow",
                        ))?;
                tbl.push(pid);
            }
        }
        self.committed_tokens = new_total_tokens;
        Ok(())
    }

    /// Maps `(global_slot, kv_head, abs_pos)` to `(PageId, in_page_token_offset, elem_offset_in_page)`.
    #[must_use]
    pub fn resolve_location(
        &self,
        global_slot: usize,
        kv_head: usize,
        abs_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Option<(PageId, usize, usize)> {
        if abs_pos >= self.committed_tokens || kv_head >= n_kv_heads {
            return None;
        }
        let tbl = self.slot_page_tables.get(global_slot)?;
        let logical_page = abs_pos / self.page_tokens;
        let in_page_tok = abs_pos % self.page_tokens;
        let page_id = *tbl.get(logical_page)?;
        let kv_dim = n_kv_heads.checked_mul(head_dim)?;
        let elem_off = in_page_tok
            .checked_mul(kv_dim)?
            .checked_add(kv_head.checked_mul(head_dim)?)?;
        Some((page_id, in_page_tok, elem_off))
    }

    /// Rolls uncommitted tail tokens and newly appended pages back to `prev_committed_tokens`.
    pub fn rollback_to(&mut self, prev_committed_tokens: usize) -> CoreResult<()> {
        if prev_committed_tokens > self.committed_tokens {
            return Err(CoreError::InvalidLayout(
                "GlobalPagedKvIndex rollback target exceeds committed_tokens",
            ));
        }
        let keep_pages = prev_committed_tokens.div_ceil(self.page_tokens);
        for tbl in &mut self.slot_page_tables {
            tbl.truncate(keep_pages);
        }
        self.committed_tokens = prev_committed_tokens;
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct SlotRollbackRecord {
    prev_cached_len: usize,
    /// Saved only for SWA slots when `prev_cached_len + planned_tokens > window_size` (bounded `<= 1024` tokens).
    /// Global slots (`!is_swa`) NEVER copy multi-GiB `k_flat`/`v_flat` — they truncate back in O(1)!
    swa_full_backup: Option<(Vec<f32>, Vec<f32>, Vec<usize>)>,
    k_conv: CausalShortConvBuf,
    v_conv: CausalShortConvBuf,
    attn_post_conv: CausalShortConvBuf,
    ffn_post_conv: CausalShortConvBuf,
}

/// Low-overhead atomic rollback checkpoint for [`Inkling2CausalDecodeSession`] (`D13` / Gate 5).
///
/// Global KV slots (`8` slots, up to `64 GiB` at `1M` context) are append-only, so this checkpoint
/// stores **zero** global KV copies (`O(1)` length truncation) while snapshotting the `3.66 MiB`
/// short-convolution histories and bounded `<= 1024`-token SWA ring windows when needed.
#[derive(Clone, Debug)]
pub struct Inkling2SessionCheckpoint {
    prev_pos: usize,
    slots: Vec<SlotRollbackRecord>,
}

/// Captures an O(1)-global-KV rollback checkpoint prior to prefill/decode over `planned_tokens`.
#[must_use]
pub fn capture_session_checkpoint(
    session: &Inkling2CausalDecodeSession,
    planned_tokens: usize,
) -> Inkling2SessionCheckpoint {
    let mut slots = Vec::with_capacity(session.slots.len());
    for s in &session.slots {
        let prev_len = s.pos_cache.len();
        let will_drain_swa = s.is_swa && prev_len.saturating_add(planned_tokens) > s.window_size;
        let swa_full_backup =
            will_drain_swa.then(|| (s.k_flat.clone(), s.v_flat.clone(), s.pos_cache.clone()));
        slots.push(SlotRollbackRecord {
            prev_cached_len: prev_len,
            swa_full_backup,
            k_conv: s.k_conv.clone(),
            v_conv: s.v_conv.clone(),
            attn_post_conv: s.attn_post_conv.clone(),
            ffn_post_conv: s.ffn_post_conv.clone(),
        });
    }
    Inkling2SessionCheckpoint {
        prev_pos: session.pos,
        slots,
    }
}

/// Restores `session` bit-exactly to `ckpt` after a mid-slice cancellation or hardware error.
pub fn rollback_session_checkpoint(
    session: &mut Inkling2CausalDecodeSession,
    ckpt: Inkling2SessionCheckpoint,
) {
    session.pos = ckpt.prev_pos;
    for (slot, rec) in session.slots.iter_mut().zip(ckpt.slots) {
        if let Some((kf, vf, pc)) = rec.swa_full_backup {
            slot.k_flat = kf;
            slot.v_flat = vf;
            slot.pos_cache = pc;
        } else {
            let elem_keep = rec.prev_cached_len.saturating_mul(slot.kv_dim);
            slot.k_flat.truncate(elem_keep);
            slot.v_flat.truncate(elem_keep);
            slot.pos_cache.truncate(rec.prev_cached_len);
        }
        slot.k_conv = rec.k_conv;
        slot.v_conv = rec.v_conv;
        slot.attn_post_conv = rec.attn_post_conv;
        slot.ffn_post_conv = rec.ffn_post_conv;
    }
}

/// Explicit receipt separating `1,048,576`-token declared capability from actual executed token
/// proof (`D13` / `F14` / Anti-Fake-Green Gate 3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2ContextExecutionProof {
    pub declared_context_baseline_tokens: u64,
    pub max_executed_context_tokens: usize,
    pub capability_1m_declared: bool,
    pub execution_1m_verified: bool,
    /// `"PASS"` iff `max_executed_context_tokens >= 1_048_576` AND `capability_1m_declared`;
    /// `"NOT_EXECUTED"` when capability is `1M` (`>= 1_048,576`) but actual execution `< 1_048_576`;
    /// `"FAILED"` if `declared_context_baseline_tokens < 1_048_576`.
    pub execution_1m_gate_status: &'static str,
}

/// Builds an honest [`Inkling2ContextExecutionProof`] separating `1M` capability from `1M` execution.
///
/// Even a `524,288`-token (`512K`) run returns `execution_1m_verified = false` and
/// `execution_1m_gate_status = "NOT_EXECUTED"` — ONLY an actual `>= 1,048,576`-token execution
/// can ever report `execution_1m_verified = true` (`"PASS"`).
#[must_use]
pub fn context_execution_proof(
    declared_context_baseline_tokens: u64,
    max_executed_context_tokens: usize,
) -> Inkling2ContextExecutionProof {
    let baseline_1m = INKLING2_CONTEXT_BASELINE_1M as usize;
    let capability_1m_declared = declared_context_baseline_tokens >= INKLING2_CONTEXT_BASELINE_1M;
    let execution_1m_verified =
        capability_1m_declared && max_executed_context_tokens >= baseline_1m;
    let execution_1m_gate_status = if !capability_1m_declared {
        "FAILED"
    } else if execution_1m_verified {
        "PASS"
    } else {
        "NOT_EXECUTED"
    };
    Inkling2ContextExecutionProof {
        declared_context_baseline_tokens,
        max_executed_context_tokens,
        capability_1m_declared,
        execution_1m_verified,
        execution_1m_gate_status,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::inkling2_fused_tvqpack::Inkling2WritebackEvalMode;
    use crate::inkling2_native_bridge::Inkling2WorkingWeights;

    fn sample_epoch() -> FusedCacheEpochKey {
        FusedCacheEpochKey {
            payload_sha256: "1f28e2f8".repeat(8),
            tokenizer_sha256: "7f332727".repeat(8),
            head_sha256: "aa11bb22".repeat(8),
            adapter_sha256: "none".to_string(),
            quant_codec: "tvq.inkling2.mixed_q4g32_ste_v1".to_string(),
            device_layout_tag: "rocm:gfx942:resident:ring1024_paged256".to_string(),
            tenant_domain: 0,
            writeback_tag: "wb:trained".to_string(),
            depth: 3,
            generation: 1,
        }
    }

    #[test]
    fn d13_eight_axis_epoch_key_isolates_every_single_axis_in_l1_and_ssd_domains() {
        let base = sample_epoch();
        let dom_pub = IsolationDomainId::authorized_public();
        let base_fp = base.epoch_fingerprint();
        let base_ssd = base.ssd_isolation_domain(dom_pub, "ctx-0");

        let mutations: Vec<(&str, FusedCacheEpochKey)> = vec![
            ("payload", {
                let mut k = base.clone();
                k.payload_sha256 = "1f3c48f5".repeat(8);
                k
            }),
            ("tokenizer", {
                let mut k = base.clone();
                k.tokenizer_sha256 = "deadbeef".repeat(8);
                k
            }),
            ("head", {
                let mut k = base.clone();
                k.head_sha256 = "none".to_string();
                k
            }),
            ("adapter", {
                let mut k = base.clone();
                k.adapter_sha256 = "cc33dd44".repeat(8);
                k
            }),
            ("quant_codec", {
                let mut k = base.clone();
                k.quant_codec = "tvq.inkling2.mixed_q2g32_ste_v1".to_string();
                k
            }),
            ("device_layout_tag", {
                let mut k = base.clone();
                k.device_layout_tag = "cpu:fp32_flat".to_string();
                k
            }),
            ("tenant_domain", {
                let mut k = base.clone();
                k.tenant_domain = 42;
                k
            }),
            ("writeback_tag", {
                let mut k = base.clone();
                k.writeback_tag = "wb:alpha:0".to_string();
                k
            }),
            ("depth", {
                let mut k = base.clone();
                k.depth = 1;
                k
            }),
            ("generation", {
                let mut k = base.clone();
                k.generation = 2;
                k
            }),
        ];

        for (axis, mutated) in mutations {
            assert_ne!(mutated, base, "axis `{axis}` must differ in Eq");
            assert_ne!(
                mutated.epoch_fingerprint(),
                base_fp,
                "axis `{axis}` must alter SHA-256 epoch_fingerprint"
            );
            assert_ne!(
                mutated.ssd_isolation_domain(dom_pub, "ctx-0"),
                base_ssd,
                "axis `{axis}` must isolate SSD KV domain"
            );
        }
    }

    #[test]
    fn d13_swa_ring_and_1m_global_paged_kv_indexing_and_rollback_invariants() {
        let mut ring = SwaRingIndex::new(1024).unwrap();
        for expected_pos in 0..1500 {
            let (abs_pos, slot) = ring.push_next();
            assert_eq!(abs_pos, expected_pos);
            assert_eq!(slot, expected_pos % 1024);
        }
        assert_eq!(ring.valid_len(), 1024);
        assert_eq!(ring.oldest_abs_pos(), 476);
        assert!(ring.resolve_elem_offset(475, 0, 8, 128).is_none());
        assert!(ring.resolve_elem_offset(476, 7, 8, 128).is_some());
        assert!(ring.resolve_elem_offset(1499, 7, 8, 128).is_some());

        // Global 1M paged KV index (`8` global slots, `256` tokens/page -> `4,096` pages/slot = `32,768` pages).
        let mut paged = GlobalPagedKvIndex::new(8, ROCM_GLOBAL_KV_PAGE_TOKENS, 1_048_576).unwrap();
        paged.reserve_up_to(1_048_576).unwrap();
        assert_eq!(paged.committed_tokens(), 1_048_576);
        assert_eq!(paged.allocated_physical_pages(), 8 * 4_096);
        let loc_last = paged.resolve_location(7, 7, 1_048_575, 8, 128).unwrap();
        assert_eq!(loc_last.1, 255);
        assert!(paged.reserve_up_to(1_048_577).is_err());

        // Rollback from 1M back to 4,096 frees all uncommitted tail pages cleanly.
        paged.rollback_to(4_096).unwrap();
        assert_eq!(paged.committed_tokens(), 4_096);
        assert_eq!(paged.allocated_physical_pages(), 8 * 16);
        assert!(paged.resolve_location(0, 0, 4_096, 8, 128).is_none());
    }

    #[test]
    fn d13_cancellation_rollback_restores_bit_exact_kv_and_short_conv_across_swa_wrap() {
        let mut weights =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 4, 2, 8, 32).unwrap();
        // Use small SWA window = 4 so stepping 5 tokens exercises SWA ring wrap/drain rollback!
        weights.spec.sliding_window_size = 4;
        let mut sess = Inkling2CausalDecodeSession::new_with_limit(&weights, 128);

        // Commit 6 prefix tokens (`pos = 6`, exceeding `window_size = 4`).
        for t in 0..6_u32 {
            let _ = sess
                .step_token(
                    &weights,
                    t + 1,
                    Inkling2WritebackEvalMode::AblateAlphaZero,
                    None,
                    None,
                    false,
                )
                .unwrap();
        }
        let reference_after_6 = sess.clone();

        // Capture checkpoint for a planned 5-token turn, mutate 3 tokens, then simulate cancellation!
        let ckpt = capture_session_checkpoint(&sess, 5);
        for t in [11_u32, 12, 13] {
            let _ = sess
                .step_token(
                    &weights,
                    t,
                    Inkling2WritebackEvalMode::AblateAlphaZero,
                    None,
                    None,
                    false,
                )
                .unwrap();
        }
        assert_eq!(sess.pos(), 9);
        rollback_session_checkpoint(&mut sess, ckpt);
        assert_eq!(sess.pos(), 6);

        // Continuing with token 21 on rolled-back `sess` MUST match clean `reference_after_6` bit-for-bit!
        let mut ref_sess = reference_after_6;
        let got = sess
            .step_token(
                &weights,
                21,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                true,
            )
            .unwrap();
        let exp = ref_sess
            .step_token(
                &weights,
                21,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                true,
            )
            .unwrap();
        assert_eq!(got.logits, exp.logits);
    }

    #[test]
    fn d13_context_execution_proof_never_confuses_1m_capability_or_512k_run_with_1m_execution() {
        let p_cold = context_execution_proof(1_048_576, 0);
        assert!(p_cold.capability_1m_declared);
        assert!(!p_cold.execution_1m_verified);
        assert_eq!(p_cold.execution_1m_gate_status, "NOT_EXECUTED");

        let p_512k = context_execution_proof(1_048_576, 524_288);
        assert!(p_512k.capability_1m_declared);
        assert!(!p_512k.execution_1m_verified);
        assert_eq!(p_512k.execution_1m_gate_status, "NOT_EXECUTED");

        let p_1m_minus_1 = context_execution_proof(1_048_576, 1_048_575);
        assert!(!p_1m_minus_1.execution_1m_verified);
        assert_eq!(p_1m_minus_1.execution_1m_gate_status, "NOT_EXECUTED");

        let p_1m = context_execution_proof(1_048_576, 1_048_576);
        assert!(p_1m.capability_1m_declared);
        assert!(p_1m.execution_1m_verified);
        assert_eq!(p_1m.execution_1m_gate_status, "PASS");

        let p_bad_spec = context_execution_proof(524_288, 524_288);
        assert!(!p_bad_spec.capability_1m_declared);
        assert!(!p_bad_spec.execution_1m_verified);
        assert_eq!(p_bad_spec.execution_1m_gate_status, "FAILED");
    }
}
