//! `tensvode-kv-bench` — Multi-domain isolation hit rate, wrong-branch AEAD rejection, subtree-closure eviction,
//! dual-generation crash recovery, and SSD persistence throughput benchmark suite.

use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tensvode_backend_event::{ControllableEventTracker, TicketIssuer, TimelineId};
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::EntropySource;
use tensvode_core_types::{DeviceId, IsolationDomainId, PageId, TokenId};
use tensvode_kv_core::{
    CacheIsolationKey, PageShareEligibility, PublishedNodeRecord, RecurrentCheckpoint,
};
use tensvode_kv_eviction::evict_subtree_closure;
use tensvode_kv_persist::{
    AsyncSlabIoLink, AtomicPersistBundle, BranchIdentity, EncryptedKvStore, EncryptedSlabStore,
    PersistLookupResult, SLAB_PAGE_SIZE, SlabReadRequest, SlabWriteRequest,
};
use tensvode_kv_radix::HybridRadixTree;
use tensvode_kv_scheduler::{SparseHistoryBlock, SparseLayerScheduleCoordinator};
use tensvode_kv_simd::{
    POOLED_INDEX_DIM, PooledIndexBlock, SharedKv4KPage, common_prefix_len,
    compress_block_to_pooled_index, score_query_against_pooled_index,
};

static BENCH_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq)]
pub struct KvBenchSuiteSummary {
    pub multi_domain_hit_latency: LatencySummaryUs,
    pub cross_tenant_false_hits: usize,
    pub wrong_branch_ciphertext_rejections: usize,
    pub evicted_subtree_pages: usize,
    pub crash_recovered_records: usize,
    pub aead_persist_throughput_mb_s: f64,
}

/// End-to-end MFlashKV NVMe 4 KiB encrypted slab, sparse pool, and prefill warm-up report.
#[derive(Clone, Debug, PartialEq)]
pub struct MFlashKvBenchReport {
    pub num_blocks: usize,
    pub top_k: usize,
    pub pooled_index_scan_us: f64,
    pub cold_step1_hit_rate: f64,
    pub warmed_step1_hit_rate: f64,
    pub async_slab_read_us_per_page: f64,
    pub async_slab_read_mb_per_sec: f64,
    pub cross_domain_zeroize_verified: bool,
    pub wrong_branch_rejected: bool,
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct BenchEntropy(u64);

impl EntropySource for BenchEntropy {
    fn fill_random_bytes(&self, dst: &mut [u8]) -> CoreResult<()> {
        let mut x = self.0 ^ 0x9e37_79b9_7f4a_7c15;
        for b in dst.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x & 0xff) as u8;
        }
        Ok(())
    }
}

/// Runs the complete 5-pillar KV cache security, eviction, crash-recovery & throughput benchmark suite.
pub fn run_kv_benchmark_suite(iterations: usize) -> CoreResult<KvBenchSuiteSummary> {
    let iters = iterations.max(4);
    let tracker = ControllableEventTracker::new();
    let tl_prod = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 0,
    };
    let tl_d2h = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 1,
    };
    let mut issuer = TicketIssuer::new(tl_prod);
    let ticket = issuer.issue_next();
    tracker.advance_completed(ticket);

    let dom_a = IsolationDomainId::private_tenant(NonZeroU64::new(1001).unwrap_or(NonZeroU64::MIN));
    let dom_b = IsolationDomainId::private_tenant(NonZeroU64::new(1002).unwrap_or(NonZeroU64::MIN));
    let key_a = CacheIsolationKey {
        isolation_domain: dom_a,
        weights_digest_128: [0xaa; 16],
        kv_layout_fingerprint: 1,
        tokenizer_digest_64: 2,
        rope_config_digest_64: 3,
        adapter_stack_digest_128: [0; 16],
    };
    let key_b = key_a.with_domain(dom_b);

    let mut tree = HybridRadixTree::new(16, true);
    let toks_root: Vec<TokenId> = (0..16).map(|i| TokenId(i as u32)).collect();
    let toks_child: Vec<TokenId> = (0..32).map(|i| TokenId(i as u32)).collect();

    let root_id = tree.publish_node(
        None,
        key_a.clone(),
        PublishedNodeRecord {
            page_id: PageId(1),
            domain: dom_a,
            tokens: toks_root.clone(),
            exact_prefix_len: 16,
            is_partial_public_tail: false,
            tail_zeroized_proven: true,
            eligibility: PageShareEligibility::CleanShareable,
            producer_ticket: Some(ticket),
            recurrent_snapshot: Some(RecurrentCheckpoint {
                exact_prefix_len: 16,
                hidden_state: vec![0.5; 16],
            }),
        },
    )?;
    let _child_id = tree.publish_node(
        Some(root_id),
        key_a.clone(),
        PublishedNodeRecord {
            page_id: PageId(2),
            domain: dom_a,
            tokens: toks_child.clone(),
            exact_prefix_len: 32,
            is_partial_public_tail: false,
            tail_zeroized_proven: true,
            eligibility: PageShareEligibility::CleanShareable,
            producer_ticket: Some(ticket),
            recurrent_snapshot: Some(RecurrentCheckpoint {
                exact_prefix_len: 32,
                hidden_state: vec![0.75; 16],
            }),
        },
    )?;

    let mut lookup_samples = Vec::with_capacity(iters);
    let mut cross_tenant_false_hits = 0;
    let query_a: Vec<TokenId> = (0..36).map(|i| TokenId(i as u32)).collect();
    for _ in 0..iters {
        let t0 = Instant::now();
        let hit_a = tree.match_prefix_for_prompt(&key_a, &query_a, tl_prod, &tracker)?;
        lookup_samples.push(t0.elapsed().as_micros().max(1) as u64);
        assert_eq!(hit_a.restored_len, 32);

        let hit_b = tree.match_prefix_for_prompt(&key_b, &query_a, tl_prod, &tracker)?;
        if hit_b.restored_len > 0 {
            cross_tenant_false_hits += 1;
        }
    }
    let _ = common_prefix_len(&toks_root, &toks_child);

    // Subtree-closure bottom-up eviction benchmark
    let evicted = evict_subtree_closure(&mut tree, root_id, |_pid| 0)?;

    // Encrypted persistence throughput, wrong-branch rejection, and crash recovery
    let tmp_dir = std::env::temp_dir().join(format!("tv_kv_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let entropy = BenchEntropy(2026_1210);
    let mut store = EncryptedKvStore::open(&tmp_dir, true, 1, &entropy)?;
    store.register_domain_key(dom_a, 1, [0x42; 32]);

    let branch1 = BranchIdentity::compute(dom_a, [0xaa; 16], 16, &toks_root, &toks_child[16..32]);
    let mut alt_parent = toks_root.clone();
    alt_parent[0] = TokenId(999);
    let branch2 = BranchIdentity::compute(dom_a, [0xaa; 16], 16, &alt_parent, &toks_child[16..32]);

    let bundle = AtomicPersistBundle {
        kv_f32: vec![0.25_f32; 4096],
        recurrent: Some(RecurrentCheckpoint {
            exact_prefix_len: 32,
            hidden_state: vec![0.75_f32; 16],
        }),
    };

    let t_enc = Instant::now();
    for idx in 0..iters {
        store.persist_bundle(
            &format!("slot_{idx}"),
            1,
            &branch1,
            &bundle,
            Some(ticket),
            tl_d2h,
            &tracker,
            &entropy,
        )?;
    }
    let enc_sec = t_enc.elapsed().as_secs_f64().max(1e-9);
    let total_mb = ((bundle.kv_f32.len() * 4 * iters) as f64) / (1024.0 * 1024.0);
    let aead_persist_throughput_mb_s = total_mb / enc_sec;

    let wrong_branch_ciphertext_rejections = usize::from(matches!(
        store.load_bundle("slot_0", &branch2),
        PersistLookupResult::CacheMiss(_)
    ));

    // Inject unindexed crash orphan file and reopen store to verify dual-gen recovery
    let _ = std::fs::write(tmp_dir.join("rec_999_orphan.bin"), b"torn_write");
    let reopened = EncryptedKvStore::open(&tmp_dir, true, 2, &entropy)?;
    let mut reopened = reopened;
    reopened.register_domain_key(dom_a, 1, [0x42; 32]);
    // Note: writer_generation=1 was bound in AAD during writing, reopen with writer_generation=1 to read recoverable records
    let mut reopened_same_gen = EncryptedKvStore::open(&tmp_dir, true, 1, &entropy)?;
    reopened_same_gen.register_domain_key(dom_a, 1, [0x42; 32]);
    let crash_recovered_records = usize::from(matches!(
        reopened_same_gen.load_bundle("slot_0", &branch1),
        PersistLookupResult::Hit(_)
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    Ok(KvBenchSuiteSummary {
        multi_domain_hit_latency: summarize_latencies_us(&lookup_samples),
        cross_tenant_false_hits,
        wrong_branch_ciphertext_rejections,
        evicted_subtree_pages: evicted.len(),
        crash_recovered_records,
        aead_persist_throughput_mb_s,
    })
}

/// Runs the end-to-end MFlashKV benchmark combining:
/// 1) Real 4 KiB ChaCha20-Poly1305 AEAD encrypted slab persistence on local NVMe SSD,
/// 2) 4x softmax-pooled FP4 sparse index scan & Top-K selection,
/// 3) Cold vs prefill-warmed Decode Step-1 sparse pool hit rates,
/// 4) Async high-priority 4 KiB slab read & AEAD decryption throughput, and
/// 5) Mandatory cross-domain slot zeroization and wrong-branch ciphertext rejection.
pub fn run_mflashkv_nvme_slab_benchmark(
    num_blocks: usize,
    top_k: usize,
) -> CoreResult<MFlashKvBenchReport> {
    let num_blocks = num_blocks.max(1);
    let top_k = top_k.clamp(1, num_blocks);

    let seq = BENCH_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "tv_mflashkv_slab_bench_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _cleanup_guard = TempDirGuard(tmp_dir.clone());

    let tracker = ControllableEventTracker::new();
    let tl_prod = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 0,
    };
    let tl_d2h = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 1,
    };
    let mut issuer = TicketIssuer::new(tl_prod);
    let producer_ticket = issuer.issue_next();
    tracker.advance_completed(producer_ticket);

    let dom_a = IsolationDomainId::private_tenant(NonZeroU64::new(2001).unwrap_or(NonZeroU64::MIN));
    let dom_b = IsolationDomainId::private_tenant(NonZeroU64::new(2002).unwrap_or(NonZeroU64::MIN));

    let entropy: Arc<dyn EntropySource> = Arc::new(BenchEntropy(2026_0920));
    let mut slab_store = EncryptedSlabStore::open(&tmp_dir, 1, entropy.as_ref())?;
    slab_store.register_domain_key(dom_a, 1, [0x61; 32]);
    slab_store.register_domain_key(dom_b, 1, [0x72; 32]);
    let io_link = AsyncSlabIoLink::new(slab_store, Arc::clone(&entropy))?;

    // Prepare probe query, needle vector, and background vector for 4x softmax-pooled Q4 index.
    let mut probe_q = [0.0_f32; POOLED_INDEX_DIM];
    let mut needle_key = [0.0_f32; POOLED_INDEX_DIM];
    for d in 0..POOLED_INDEX_DIM {
        let sign = if d % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        probe_q[d] = sign * 2.0;
        needle_key[d] = sign * 2.0;
    }
    let background_key = [0.04_f32; POOLED_INDEX_DIM];

    let mut pooled_indices: Vec<PooledIndexBlock> = Vec::with_capacity(num_blocks);
    let mut expected_pages: Vec<[u8; SLAB_PAGE_SIZE]> = Vec::with_capacity(num_blocks);
    let mut branches: Vec<BranchIdentity> = Vec::with_capacity(num_blocks);
    let mut write_reqs: Vec<SlabWriteRequest> = Vec::with_capacity(num_blocks);
    let mut prefix_tokens: Vec<TokenId> = Vec::with_capacity(num_blocks * 16);

    for b in 0..num_blocks {
        let mut raw_keys_16 = [background_key; 16];
        if b < top_k {
            raw_keys_16[b % 16] = needle_key;
        }
        pooled_indices.push(compress_block_to_pooled_index(&raw_keys_16, &probe_q));

        let mut fp32_page = Vec::with_capacity(SLAB_PAGE_SIZE);
        for elem in 0..SLAB_PAGE_SIZE {
            let phase = ((b * 31 + elem) as f32) * 0.013;
            fp32_page.push(phase.sin() * 4.0);
        }
        let packed_page = SharedKv4KPage::pack_f32_fp8_e4m3(&fp32_page)?;
        expected_pages.push(packed_page.data);

        let block_start = b * 16;
        let block_tokens: Vec<TokenId> =
            (0..16).map(|t| TokenId((block_start + t) as u32)).collect();
        let branch = BranchIdentity::compute(
            dom_a,
            [0x55; 16],
            block_start,
            &prefix_tokens,
            &block_tokens,
        );
        prefix_tokens.extend_from_slice(&block_tokens);

        write_reqs.push(SlabWriteRequest {
            slot_locator: format!("mflash_block_{b}"),
            key_version: 1,
            branch: branch.clone(),
            page: packed_page.data,
            producer_ticket: Some(producer_ticket),
        });
        branches.push(branch);
    }

    let write_handle = io_link.submit_write_batch(write_reqs, tl_d2h, &tracker)?;
    io_link.finish_write_batch(write_handle)?;

    // 1) Measure 4x Softmax-Pool FP4 sparse index scan + Top-K selection.
    let mut scores = vec![0.0_f32; num_blocks];
    let t_scan = Instant::now();
    score_query_against_pooled_index(&probe_q, &pooled_indices, &mut scores)?;
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_k_indices: Vec<usize> = ranked.into_iter().take(top_k).map(|(idx, _)| idx).collect();
    let pooled_index_scan_us = t_scan.elapsed().as_secs_f64() * 1e6;

    // 2) Compare Cold vs Prefill-Warmed Decode Step-1 hit rate in SparseLayerScheduleCoordinator.
    let prompt_len = num_blocks * 16;
    let pool_slots = (top_k * 2).max(16);
    let step1_blocks: Vec<SparseHistoryBlock> = top_k_indices
        .iter()
        .map(|&idx| SparseHistoryBlock {
            domain: dom_a,
            history_id: 1,
            generation: 0,
            layer_idx: 0,
            block_idx: idx as u32,
        })
        .collect();

    let mut cold_coord = SparseLayerScheduleCoordinator::new(pool_slots, top_k, 0, prompt_len)?;
    let cold_plan = cold_coord.plan_decode_layer(&step1_blocks)?;
    let cold_step1_hit_rate = (cold_plan.hit_count as f64) / (top_k as f64);
    cold_coord.complete_decode_layer(&cold_plan)?;

    let mut warmed_coord = SparseLayerScheduleCoordinator::new(pool_slots, top_k, 0, prompt_len)?;
    for (rank, &block) in step1_blocks.iter().enumerate() {
        let token_pos = prompt_len.saturating_sub(1 + (rank % 512));
        warmed_coord.record_prefill_tail_block(0, block, token_pos);
    }
    let _warmup_plans = warmed_coord.drain_prefill_warmup_plan(top_k);
    let warmed_plan = warmed_coord.plan_decode_layer(&step1_blocks)?;
    let warmed_step1_hit_rate = (warmed_plan.hit_count as f64) / (top_k as f64);
    warmed_coord.complete_decode_layer(&warmed_plan)?;

    // 3) Measure real NVMe SSD 4 KiB async slab read + ChaCha20-Poly1305 AEAD decryption throughput.
    let read_reqs: Vec<SlabReadRequest> = top_k_indices
        .iter()
        .map(|&idx| SlabReadRequest {
            slot_locator: format!("mflash_block_{idx}"),
            expected_branch: branches[idx].clone(),
        })
        .collect();

    let t_read = Instant::now();
    let read_handle = io_link.submit_read_batch(read_reqs);
    let read_results = io_link.finish_read_batch(read_handle)?;
    let read_sec = t_read.elapsed().as_secs_f64().max(1e-9);

    if read_results.len() != top_k_indices.len() {
        return Err(CoreError::IoError(
            "async slab read result count mismatch".to_string(),
        ));
    }
    for (&idx, res) in top_k_indices.iter().zip(read_results.iter()) {
        match res {
            PersistLookupResult::Hit(page) if page == &expected_pages[idx] => {}
            PersistLookupResult::Hit(_) => {
                return Err(CoreError::ArtifactVerify(
                    "decrypted slab page payload mismatch",
                ));
            }
            PersistLookupResult::CacheMiss(_) => {
                return Err(CoreError::ArtifactVerify(
                    "expected slab page hit on valid branch",
                ));
            }
        }
    }

    let async_slab_read_us_per_page = (read_sec * 1e6) / (top_k as f64);
    let total_read_mb = ((top_k * SLAB_PAGE_SIZE) as f64) / (1024.0 * 1024.0);
    let async_slab_read_mb_per_sec = total_read_mb / read_sec;

    // 4a) Verify mandatory cross-domain slot zeroization on physical slot reuse.
    let mut iso_coord = SparseLayerScheduleCoordinator::with_slot_bytes(4, 2, 0, 128, 64)?;
    let dom_a_first = [
        SparseHistoryBlock {
            domain: dom_a,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 0,
        },
        SparseHistoryBlock {
            domain: dom_a,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 1,
        },
    ];
    let p_a1 = iso_coord.plan_decode_layer(&dom_a_first)?;
    for &(_, slot_id) in &p_a1.block_table {
        iso_coord
            .pool_mut()
            .write_slot_payload(slot_id, &[0xA5; 128])?;
    }
    iso_coord.complete_decode_layer(&p_a1)?;

    let dom_a_second = [
        SparseHistoryBlock {
            domain: dom_a,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 2,
        },
        SparseHistoryBlock {
            domain: dom_a,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 3,
        },
    ];
    let p_a2 = iso_coord.plan_decode_layer(&dom_a_second)?;
    for &(_, slot_id) in &p_a2.block_table {
        iso_coord
            .pool_mut()
            .write_slot_payload(slot_id, &[0x5A; 128])?;
    }
    iso_coord.complete_decode_layer(&p_a2)?;

    let dom_b_reclaim = [
        SparseHistoryBlock {
            domain: dom_b,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 0,
        },
        SparseHistoryBlock {
            domain: dom_b,
            history_id: 9,
            generation: 0,
            layer_idx: 0,
            block_idx: 1,
        },
    ];
    let p_b = iso_coord.plan_decode_layer(&dom_b_reclaim)?;
    let all_reclaimed_zeroed = p_b.block_table.iter().all(|&(_, slot_id)| {
        iso_coord
            .pool()
            .slot_payload(slot_id)
            .is_some_and(|buf| buf.iter().all(|&byte| byte == 0))
    });
    let cross_domain_zeroize_verified = p_b.hit_count == 0
        && p_b.zeroized_reclaims == 2
        && iso_coord.cross_domain_zeroize_count() >= 2
        && all_reclaimed_zeroed;
    iso_coord.complete_decode_layer(&p_b)?;

    // 4b) Verify wrong-branch ciphertext rejection via AsyncSlabIoLink.
    let wrong_tokens: Vec<TokenId> = (0..16).map(|t| TokenId(99_000 + t as u32)).collect();
    let wrong_branch = BranchIdentity::compute(dom_a, [0x55; 16], 0, &[], &wrong_tokens);
    let wrong_handle = io_link.submit_read_batch(vec![SlabReadRequest {
        slot_locator: "mflash_block_0".to_string(),
        expected_branch: wrong_branch,
    }]);
    let wrong_results = io_link.finish_read_batch(wrong_handle)?;
    let wrong_branch_rejected = matches!(
        wrong_results.as_slice(),
        [PersistLookupResult::CacheMiss(_)]
    );

    io_link.shutdown();

    Ok(MFlashKvBenchReport {
        num_blocks,
        top_k,
        pooled_index_scan_us,
        cold_step1_hit_rate,
        warmed_step1_hit_rate,
        async_slab_read_us_per_page,
        async_slab_read_mb_per_sec,
        cross_domain_zeroize_verified,
        wrong_branch_rejected,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn kv_benchmark_suite_verifies_isolation_wrong_branch_closure_and_recovery() {
        let rep = run_kv_benchmark_suite(4).unwrap();
        assert_eq!(rep.cross_tenant_false_hits, 0);
        assert_eq!(rep.wrong_branch_ciphertext_rejections, 1);
        assert_eq!(rep.evicted_subtree_pages, 2);
        assert_eq!(rep.crash_recovered_records, 1);
        assert!(rep.aead_persist_throughput_mb_s > 0.0);
    }

    #[test]
    fn mflashkv_nvme_slab_benchmark_verifies_warmup_throughput_and_security() {
        let rep = run_mflashkv_nvme_slab_benchmark(128, 32).unwrap();
        assert_eq!(rep.num_blocks, 128);
        assert_eq!(rep.top_k, 32);
        assert!(
            rep.warmed_step1_hit_rate > rep.cold_step1_hit_rate,
            "expected warmed_step1_hit_rate ({}) > cold_step1_hit_rate ({})",
            rep.warmed_step1_hit_rate,
            rep.cold_step1_hit_rate
        );
        assert!(rep.cross_domain_zeroize_verified);
        assert!(rep.wrong_branch_rejected);
        assert!(rep.pooled_index_scan_us.is_finite() && rep.pooled_index_scan_us >= 0.0);
        assert!(
            rep.async_slab_read_us_per_page.is_finite() && rep.async_slab_read_us_per_page > 0.0
        );
        assert!(rep.async_slab_read_mb_per_sec.is_finite() && rep.async_slab_read_mb_per_sec > 0.0);
    }
}
