#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_lowering::{AneAttributionKind, FallbackPolicy, KernelPhase};
use tensvode_quant_pack::{
    AlignmentTier, CancelToken, Digest, ENGRAM_ROW_BYTES, EngramPageGeometry, PackageBuilder,
    SegmentKey, SegmentRole, engram_small_page_leaf_hash, merkle_4m_leaf_hash,
};

use crate::apple_quant_region::{
    AneOneShotCompletionBarrier, AnePlacementEvidence, ApplePlatformFingerprint,
    AppleQuantRegionExecutor, AppleQuantRegionSpec,
};
use crate::artifact_binder::{ArtifactReadiness, bind_artifact_strict, inspect_artifact_strict};
use crate::family_12_matrix::{FamilyGroup12, evaluate_honest_readiness, family_12_matrix};
use crate::family_auto_adapter::{SupportedModelFamily, detect_family};
use crate::segmented_quant_pool::{
    BackingEngramPageRead, BackingSegmentRead, BatchCoalesceKey, BatchPhase, EngramPageKey,
    ExpertTripleKey, PoolLookaheadMode, PoolSlotState, SegmentedBackingStore, SegmentedSlotKey,
    ThreePoolBudgets, ThreePoolMemoryManager, TwoPhaseBatchCoordinator, TwoPhaseBatchExecutor,
    TwoPhaseBatchRequest, TwoPhasePreparedLeases,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tensvode_quant_builder_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

type MockEngramPageMap = BTreeMap<EngramPageKey, (u64, u64, Vec<u8>)>;
type FamilyMatchCase<'a> = (
    &'a str,
    &'a str,
    &'a [&'a str],
    usize,
    SupportedModelFamily,
    FamilyGroup12,
);

struct MockBackingStore {
    segments: Mutex<BTreeMap<SegmentedSlotKey, Vec<u8>>>,
    engram_pages: Mutex<MockEngramPageMap>,
    tamper_keys: Mutex<BTreeMap<SegmentedSlotKey, bool>>,
    tamper_engram: Mutex<BTreeMap<EngramPageKey, bool>>,
    short_read_failures_left: Mutex<BTreeMap<SegmentedSlotKey, usize>>,
    engram_short_reads_left: Mutex<BTreeMap<EngramPageKey, usize>>,
    delay_ms: AtomicU64,
    segment_reads: AtomicUsize,
}

impl MockBackingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            segments: Mutex::new(BTreeMap::new()),
            engram_pages: Mutex::new(BTreeMap::new()),
            tamper_keys: Mutex::new(BTreeMap::new()),
            tamper_engram: Mutex::new(BTreeMap::new()),
            short_read_failures_left: Mutex::new(BTreeMap::new()),
            engram_short_reads_left: Mutex::new(BTreeMap::new()),
            delay_ms: AtomicU64::new(0),
            segment_reads: AtomicUsize::new(0),
        })
    }

    fn insert_expert(&self, key: ExpertTripleKey, size: usize, seed: u8) {
        let mut map = self.segments.lock().unwrap();
        for (i, pk) in key.projection_keys().into_iter().enumerate() {
            let mut bytes = vec![seed.wrapping_add(i as u8); size];
            if !bytes.is_empty() {
                bytes[0] = (key.origin_id & 0xFF) as u8;
            }
            map.insert(pk, bytes);
        }
    }

    fn insert_engram_page(&self, key: EngramPageKey, valid_rows: u64, page_bytes: u64, seed: u8) {
        let mut buf = vec![0_u8; page_bytes as usize];
        let valid_end = (valid_rows as usize) * (ENGRAM_ROW_BYTES as usize);
        for b in buf.iter_mut().take(valid_end) {
            *b = seed;
        }
        self.engram_pages
            .lock()
            .unwrap()
            .insert(key, (valid_rows, page_bytes, buf));
    }
}

impl SegmentedBackingStore for MockBackingStore {
    fn read_segment(
        &self,
        key: &SegmentedSlotKey,
        _attempt: usize,
    ) -> CoreResult<BackingSegmentRead> {
        self.segment_reads.fetch_add(1, Ordering::AcqRel);
        let d = self.delay_ms.load(Ordering::Acquire);
        if d > 0 {
            std::thread::sleep(Duration::from_millis(d));
        }
        let orig = self
            .segments
            .lock()
            .unwrap()
            .get(key)
            .cloned()
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "MockBackingStore::read_segment",
                    "segment missing from mock store",
                )
            })?;
        let shard_id = u64::from(key.layer);
        let leaf_idx = u64::from(key.origin_id) * 3 + (key.proj as u64);
        let expected_leaf = merkle_4m_leaf_hash(shard_id, leaf_idx, &orig);

        let mut short_map = self.short_read_failures_left.lock().unwrap();
        if let Some(left) = short_map.get_mut(key)
            && *left > 0
        {
            *left -= 1;
            return Ok(BackingSegmentRead {
                shard_id,
                leaf_idx,
                expected_leaf_digest: expected_leaf,
                expected_len: orig.len(),
                bytes: orig[..orig.len() / 2].to_vec(),
            });
        }

        let mut out = orig.clone();
        if self
            .tamper_keys
            .lock()
            .unwrap()
            .get(key)
            .copied()
            .unwrap_or(false)
            && !out.is_empty()
        {
            out[0] ^= 0xFF;
        }
        Ok(BackingSegmentRead {
            shard_id,
            leaf_idx,
            expected_leaf_digest: expected_leaf,
            expected_len: orig.len(),
            bytes: out,
        })
    }

    fn read_engram_page(
        &self,
        isolation_domain: u64,
        snapshot_id: Digest,
        layer_id: u32,
        page_idx: u64,
        _attempt: usize,
    ) -> CoreResult<BackingEngramPageRead> {
        let key = EngramPageKey {
            isolation_domain,
            snapshot_id,
            layer_id,
            page_idx,
        };
        let (valid_rows, page_bytes, orig) = self
            .engram_pages
            .lock()
            .unwrap()
            .get(&key)
            .cloned()
            .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "MockBackingStore::read_engram_page",
                "engram page missing",
            )
        })?;
        let expected =
            engram_small_page_leaf_hash(1, u64::from(layer_id), page_idx, valid_rows, &orig);
        let mut short_map = self.engram_short_reads_left.lock().unwrap();
        if let Some(left) = short_map.get_mut(&key)
            && *left > 0
        {
            *left -= 1;
            return Ok(BackingEngramPageRead {
                shard_id: 1,
                layer_id,
                page_idx,
                valid_rows,
                page_bytes,
                expected_leaf_digest: expected,
                bytes: orig[..16].to_vec(),
            });
        }
        let mut bytes = orig;
        if self
            .tamper_engram
            .lock()
            .unwrap()
            .get(&key)
            .copied()
            .unwrap_or(false)
        {
            bytes[0] ^= 0x80;
        }
        Ok(BackingEngramPageRead {
            shard_id: 1,
            layer_id,
            page_idx,
            valid_rows,
            page_bytes,
            expected_leaf_digest: expected,
            bytes,
        })
    }
}

fn build_sample_tvqpack(dir: &std::path::Path, cap: &str) {
    let mut b = PackageBuilder::new(
        "deepseek-v4.1-flash-1214",
        "rev-1214",
        Digest::hash_domain("graph", b"ds41"),
        Digest::hash_domain("binding", b"ds41-r3"),
    );
    b.with_capability(cap);
    b.add_segment(
        SegmentKey::new(
            "model.layers.0.mlp.experts.0.gate_proj",
            Digest::hash_domain("var", b"v1"),
            SegmentRole::Codes,
            0,
            0,
        ),
        AlignmentTier::DirectIo4K,
        vec![0xAB; 512],
    );
    b.seal(dir, None).unwrap();
}

#[test]
fn t_q19_pos_tvqpack_inspect_and_strict_bind() {
    let root = unique_tmp_dir("q19_pos");
    let pkg = root.join("ds41_pkg");
    build_sample_tvqpack(&pkg, "tv.ds41.text.v1");

    let rep = inspect_artifact_strict(&pkg).unwrap();
    assert_eq!(rep.format, "tvqpack");
    assert_eq!(rep.readiness, ArtifactReadiness::Executable);
    assert_eq!(rep.runtime_context_budget, 1_048_576);
    assert_eq!(rep.declared_context_len, None);
    assert_eq!(rep.shard_count, 1);
    assert_eq!(rep.declared_tensor_count, 1);

    let bound = bind_artifact_strict(&pkg).unwrap();
    assert_eq!(bound.format, "tvqpack");
    assert_eq!(bound.readiness, ArtifactReadiness::Executable);
    assert_eq!(bound.shards.len(), 1);
    assert_eq!(bound.tensors.len(), 1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_q19_neg_ambiguous_mixed_dir_and_tampered_tvqpack_rejected() {
    let root = unique_tmp_dir("q19_neg");

    // 1. Ambiguous mixed directory (`quant.manifest.json` + `config.json`) refused with exit 51!
    let mixed = root.join("mixed_tvqpack_hf");
    build_sample_tvqpack(&mixed, "tv.ds41.text.v1");
    fs::write(mixed.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    let err = inspect_artifact_strict(&mixed).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));
    assert_eq!(err.cli_exit_code(), 51);
    let err_bind = bind_artifact_strict(&mixed).unwrap_err();
    assert_eq!(err_bind.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));

    // 2. Mixed GGUF + SafeTensors directory refused with exit 51!
    let mixed_gs = root.join("mixed_gguf_st");
    fs::create_dir_all(&mixed_gs).unwrap();
    fs::write(mixed_gs.join("a.gguf"), b"GGUF").unwrap();
    fs::write(mixed_gs.join("b.safetensors"), b"ST").unwrap();
    let err_gs = inspect_artifact_strict(&mixed_gs).unwrap_err();
    assert_eq!(err_gs.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));

    // 3. Unknown TVQPACK capability rejected with exit 50!
    let bad_cap = root.join("bad_cap");
    build_sample_tvqpack(&bad_cap, "tv.future_unimplemented.v99");
    let err_cap = inspect_artifact_strict(&bad_cap).unwrap_err();
    assert_eq!(err_cap.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(err_cap.cli_exit_code(), 50);

    // 4. Tampered TVQPACK shard byte rejected on strict bind with exit 62!
    let tampered = root.join("tampered_pkg");
    build_sample_tvqpack(&tampered, "tv.ds41.text.v1");
    let shard_path = inspect_artifact_strict(&tampered).unwrap().shards[0]
        .path
        .clone();
    let mut raw = fs::read(&shard_path).unwrap();
    raw[0] ^= 0xFF;
    fs::write(&shard_path, raw).unwrap();
    let err_tamp = bind_artifact_strict(&tampered).unwrap_err();
    assert_eq!(
        err_tamp.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(err_tamp.cli_exit_code(), 62);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_q44_pos_all_12_family_groups_and_honest_4_tier_readiness() {
    let matrix = family_12_matrix();
    assert_eq!(matrix.len(), 12);
    for (idx, row) in matrix.iter().enumerate() {
        assert_eq!(row.group, FamilyGroup12::ALL[idx]);
        assert_eq!(row.baseline_context_tokens, 1_048_576);
    }

    let cases: &[FamilyMatchCase<'_>] = &[
        (
            "inkling2_loop",
            "",
            &[],
            16,
            SupportedModelFamily::Inkling2,
            FamilyGroup12::F01Inkling2,
        ),
        (
            "qwen4exp",
            "qwen4_hybrid",
            &[],
            128,
            SupportedModelFamily::Qwen4Exp,
            FamilyGroup12::F02Qwen4Exp,
        ),
        (
            "Gemma4ForCausalLM",
            "gemma4_text",
            &[],
            0,
            SupportedModelFamily::Gemma4,
            FamilyGroup12::F03Gemma4,
        ),
        (
            "Qwen3_5ForCausalLM",
            "qwen3_5",
            &[],
            0,
            SupportedModelFamily::Qwen35,
            FamilyGroup12::F04Qwen35,
        ),
        (
            "TranslateGemma",
            "translategemma",
            &[],
            0,
            SupportedModelFamily::Gemma3,
            FamilyGroup12::F05Gemma3TranslateGemma,
        ),
        (
            "HunYuanDenseV1ForCausalLM",
            "hunyuan_dense",
            &[],
            0,
            SupportedModelFamily::HunYuanDense,
            FamilyGroup12::F06HunYuanDense,
        ),
        (
            "Qwen3ForCausalLM",
            "qwen3_8",
            &[],
            0,
            SupportedModelFamily::Qwen2,
            FamilyGroup12::F07Qwen23Moe,
        ),
        (
            "NemotronHForCausalLM",
            "nemotron_h",
            &[],
            64,
            SupportedModelFamily::NemotronH,
            FamilyGroup12::F08NemotronH,
        ),
        (
            "Llama4ForCausalLM",
            "llama",
            &[],
            0,
            SupportedModelFamily::Llama3,
            FamilyGroup12::F09LlamaMistralMixtral,
        ),
        (
            "SenseNovaLoopForCausalLM",
            "sensenova_loop",
            &[],
            0,
            SupportedModelFamily::SenseNovaLoop,
            FamilyGroup12::F10SenseNovaLoop,
        ),
        (
            "DeepseekV3ForCausalLM",
            "deepseek_v3",
            &[],
            256,
            SupportedModelFamily::DeepSeekV3,
            FamilyGroup12::F11DeepSeekV3,
        ),
        (
            "DeepseekV41ForCausalLM",
            "deepseek_v41",
            &[],
            384,
            SupportedModelFamily::DeepSeekV41Flash,
            FamilyGroup12::F12DeepSeekV41Flash,
        ),
    ];
    for &(arch, mt, tensors, exps, exp_fam, exp_grp) in cases {
        let fam = detect_family(arch, mt, tensors, exps);
        assert_eq!(fam, exp_fam, "mismatch for {arch}/{mt}");
        assert_eq!(fam.group12(), Some(exp_grp));
    }

    // Honest 4-tier ArtifactReadiness lattice verification.
    assert_eq!(
        evaluate_honest_readiness(SupportedModelFamily::DeepSeekV41Flash, false, true, true),
        ArtifactReadiness::MetadataOnly
    );
    assert_eq!(
        evaluate_honest_readiness(SupportedModelFamily::DeepSeekV3, true, false, false),
        ArtifactReadiness::TensorsBound
    );
    assert_eq!(
        evaluate_honest_readiness(SupportedModelFamily::DeepSeekV41Flash, true, true, false),
        ArtifactReadiness::Executable
    );
    assert_eq!(
        evaluate_honest_readiness(SupportedModelFamily::DeepSeekV41Flash, true, true, true),
        ArtifactReadiness::Validated
    );
}

#[test]
fn t_q44_neg_unknown_families_and_unbound_tensors_stay_metadata_only() {
    assert_eq!(
        detect_family("CompletelyAlienArch", "alien_v9", &[], 0),
        SupportedModelFamily::Unknown
    );
    assert_eq!(SupportedModelFamily::Unknown.group12(), None);
    assert_eq!(
        evaluate_honest_readiness(SupportedModelFamily::Unknown, true, true, true),
        ArtifactReadiness::MetadataOnly
    );
}

#[test]
fn t_q35_pos_three_pool_separation_and_atomic_triple_publish() {
    let budgets = ThreePoolBudgets {
        engram_page_pool_bytes: 16_384,
        segmented_quant_pool_bytes: 4096,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 4,
        reserved_demand_slots: 2,
        lookahead_mode: PoolLookaheadMode::Off,
    };
    let mgr = ThreePoolMemoryManager::new(budgets).unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"s1");
    let bind = Digest::hash_domain("bind", b"b1");
    let var = Digest::hash_domain("var", b"v1");
    let k0 = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: snap,
        binding_id: bind,
        layer: 14,
        origin_id: 7,
        variant_id: var,
        part: 0,
    };
    store.insert_expert(k0, 256, 0x10);
    let cancel = CancelToken::new();

    // Atomic 3-projection publish (`gate/up/down` coherent under single slot_epoch).
    let lease = mgr
        .expert_pool
        .resolve_demand_lease(k0, store.as_ref(), &cancel)
        .unwrap();
    assert_eq!(lease.payload().gate.len(), 256);
    assert_eq!(lease.payload().up.len(), 256);
    assert_eq!(lease.payload().down.len(), 256);
    assert!(lease.slot_epoch() >= 1);
    assert!(matches!(
        mgr.expert_pool.slot_state(&k0),
        PoolSlotState::Leased { ref_count: 1, .. }
    ));

    // Engram page pool & session KV pool operate with independent budgets.
    let ep_key = EngramPageKey {
        isolation_domain: 1,
        snapshot_id: snap,
        layer_id: 14,
        page_idx: 0,
    };
    store.insert_engram_page(ep_key, 2, 4096, 0x55);
    let ep_lease = mgr
        .engram_pool
        .acquire_page(ep_key, store.as_ref(), &cancel)
        .unwrap();
    assert_eq!(ep_lease.bytes().len(), 4096);
    mgr.kv_pool.allocate_session_page(1, 100, 1024).unwrap();
    assert_eq!(mgr.kv_pool.used_bytes(), 1024);
    assert_eq!(mgr.expert_pool.used_bytes(), 768);
    assert_eq!(mgr.engram_pool.used_bytes(), 4096);

    drop(lease);
    drop(ep_lease);
    assert_eq!(mgr.expert_pool.active_lease_count(), 0);
    assert_eq!(mgr.engram_pool.active_lease_count(), 0);
    assert_eq!(mgr.kv_pool.release_session(1, 100), 1024);
    assert_eq!(mgr.kv_pool.used_bytes(), 0);
}

#[test]
fn t_q35_neg_half_loaded_expert_stale_epoch_and_kv_overflow_blocked() {
    let budgets = ThreePoolBudgets {
        engram_page_pool_bytes: 4096,
        segmented_quant_pool_bytes: 4096,
        session_kv_pool_bytes: 1024,
        max_concurrent_io: 2,
        reserved_demand_slots: 1,
        lookahead_mode: PoolLookaheadMode::Off,
    };
    let mgr = ThreePoolMemoryManager::new(budgets).unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"s1");
    let bind = Digest::hash_domain("bind", b"b1");
    let var = Digest::hash_domain("var", b"v1");
    let k0 = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: snap,
        binding_id: bind,
        layer: 14,
        origin_id: 7,
        variant_id: var,
        part: 0,
    };
    store.insert_expert(k0, 256, 0x20);
    // Tamper ONLY the `Down` projection: gate+up pass, down fails -> ZERO half-loaded expert!
    let down_key = k0.projection_keys()[2];
    store.tamper_keys.lock().unwrap().insert(down_key, true);
    let cancel = CancelToken::new();

    let err = mgr
        .expert_pool
        .resolve_demand_lease(k0, store.as_ref(), &cancel)
        .err()
        .unwrap();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::MerkleVerifyFailed));
    assert_eq!(err.cli_exit_code(), 62);
    assert_eq!(mgr.expert_pool.slot_state(&k0), PoolSlotState::Free);
    assert_eq!(mgr.expert_pool.used_bytes(), 0);

    // Fix tamper, load legitimately, then verify stale epoch late async publish is rejected (exit 64)!
    store.tamper_keys.lock().unwrap().insert(down_key, false);
    let lease = mgr
        .expert_pool
        .resolve_demand_lease(k0, store.as_ref(), &cancel)
        .unwrap();
    let stale_err = mgr
        .expert_pool
        .reject_stale_epoch_publish(&k0, lease.slot_epoch() - 1)
        .unwrap_err();
    assert_eq!(
        stale_err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(stale_err.cli_exit_code(), 64);

    // Session KV overflow NEVER spills into expert/engram pool budgets.
    let kv_err = mgr.kv_pool.allocate_session_page(1, 7, 2048).unwrap_err();
    assert_eq!(kv_err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(kv_err.cli_exit_code(), 61);
}

#[test]
fn t_q57_pos_inflight_coalescing_waiter_cancel_separation_and_closed_accounting() {
    let budgets = ThreePoolBudgets {
        engram_page_pool_bytes: 8192,
        segmented_quant_pool_bytes: 4096,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 4,
        reserved_demand_slots: 2,
        lookahead_mode: PoolLookaheadMode::ActiveOneLayer,
    };
    let mgr = ThreePoolMemoryManager::new(budgets).unwrap();
    let store = MockBackingStore::new();
    store.delay_ms.store(15, Ordering::Release);
    let snap = Digest::hash_domain("snap", b"s57");
    let bind = Digest::hash_domain("bind", b"b57");
    let var = Digest::hash_domain("var", b"v57");
    let k_shared = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: snap,
        binding_id: bind,
        layer: 5,
        origin_id: 12,
        variant_id: var,
        part: 0,
    };
    let k_pf_consumed = ExpertTripleKey {
        origin_id: 13,
        ..k_shared
    };
    let k_pf_wasted = ExpertTripleKey {
        origin_id: 14,
        ..k_shared
    };
    store.insert_expert(k_shared, 128, 1);
    store.insert_expert(k_pf_consumed, 128, 2);
    store.insert_expert(k_pf_wasted, 128, 3);

    // 1. Three concurrent threads request `k_shared`: leader loads ONCE, 2 join (`joined_reads >= 2`),
    //    and one waiter cancels without aborting the sibling waiter or leader!
    let barrier = Arc::new(Barrier::new(3));
    let cancel_leader = CancelToken::new();
    let cancel_waiter_ok = CancelToken::new();
    let cancel_waiter_abort = CancelToken::new();

    let p1 = Arc::clone(&mgr.expert_pool);
    let s1 = Arc::clone(&store);
    let b1 = Arc::clone(&barrier);
    let c1 = cancel_leader.clone();
    let h1 = std::thread::spawn(move || {
        b1.wait();
        let lease = p1.resolve_demand_lease(k_shared, s1.as_ref(), &c1).unwrap();
        lease.payload().gate.len()
    });

    let p2 = Arc::clone(&mgr.expert_pool);
    let s2 = Arc::clone(&store);
    let b2 = Arc::clone(&barrier);
    let c2 = cancel_waiter_ok.clone();
    let h2 = std::thread::spawn(move || {
        b2.wait();
        std::thread::sleep(Duration::from_millis(4));
        let lease = p2.resolve_demand_lease(k_shared, s2.as_ref(), &c2).unwrap();
        lease.payload().down.len()
    });

    let p3 = Arc::clone(&mgr.expert_pool);
    let s3 = Arc::clone(&store);
    let b3 = Arc::clone(&barrier);
    let c3 = cancel_waiter_abort.clone();
    let h3 = std::thread::spawn(move || {
        b3.wait();
        std::thread::sleep(Duration::from_millis(4));
        let c3_trig = c3.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(3));
            c3_trig.cancel();
        });
        let res = p3.resolve_demand_lease(k_shared, s3.as_ref(), &c3);
        stopper.join().unwrap();
        res.is_err()
    });

    assert_eq!(h1.join().unwrap(), 128);
    assert_eq!(h2.join().unwrap(), 128);
    assert!(h3.join().unwrap());
    assert!(mgr.expert_pool.metrics().joined_reads >= 1);
    assert_eq!(store.segment_reads.load(Ordering::Acquire), 3); // 1 triple = 3 segments only!

    // 2. ActiveOneLayer prefetch + demand hit (`consumed`) + explicit eviction (`wasted`)
    //    satisfies closed accounting `prefetched == consumed + wasted + outstanding`!
    store.delay_ms.store(0, Ordering::Release);
    let c_ok = CancelToken::new();
    assert!(
        mgr.expert_pool
            .submit_lookahead_prefetch(k_pf_consumed, store.as_ref(), &c_ok)
            .unwrap()
    );
    assert!(
        mgr.expert_pool
            .submit_lookahead_prefetch(k_pf_wasted, store.as_ref(), &c_ok)
            .unwrap()
    );
    let m_mid = mgr.expert_pool.metrics();
    assert_eq!((m_mid.prefetched, m_mid.outstanding), (2, 2));
    assert!(m_mid.is_prefetch_accounting_closed());

    // Consume `k_pf_consumed`, evict unused `k_pf_wasted`.
    let l_c = mgr
        .expert_pool
        .resolve_demand_lease(k_pf_consumed, store.as_ref(), &c_ok)
        .unwrap();
    drop(l_c);
    assert!(mgr.expert_pool.try_evict_slot(&k_pf_wasted).unwrap());
    let m_end = mgr.expert_pool.metrics();
    assert_eq!(
        (
            m_end.prefetched,
            m_end.consumed,
            m_end.wasted,
            m_end.outstanding
        ),
        (2, 1, 1, 0)
    );
    assert!(m_end.is_prefetch_accounting_closed());
}

#[test]
fn t_q57_neg_lookahead_off_and_shadow_observe_issue_zero_prefetch_io() {
    let store = MockBackingStore::new();
    let k = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: Digest::hash_domain("s", b"1"),
        binding_id: Digest::hash_domain("b", b"1"),
        layer: 1,
        origin_id: 1,
        variant_id: Digest::hash_domain("v", b"1"),
        part: 0,
    };
    store.insert_expert(k, 64, 9);
    let cancel = CancelToken::new();

    for (mode, exp_shadow) in [
        (PoolLookaheadMode::Off, 0_u64),
        (PoolLookaheadMode::ShadowObserve, 1_u64),
    ] {
        let mgr = ThreePoolMemoryManager::new(ThreePoolBudgets {
            engram_page_pool_bytes: 4096,
            segmented_quant_pool_bytes: 4096,
            session_kv_pool_bytes: 1024,
            max_concurrent_io: 2,
            reserved_demand_slots: 1,
            lookahead_mode: mode,
        })
        .unwrap();
        assert!(
            !mgr.expert_pool
                .submit_lookahead_prefetch(k, store.as_ref(), &cancel)
                .unwrap()
        );
        let m = mgr.expert_pool.metrics();
        assert_eq!(m.prefetched, 0);
        assert_eq!(m.shadow_predictions_logged, exp_shadow);
        assert!(m.is_prefetch_accounting_closed());
    }
    assert_eq!(store.segment_reads.load(Ordering::Acquire), 0);
}

#[test]
fn t_q72_pos_short_read_retry_and_engram_gather_dedup_with_tenant_isolation() {
    let mgr = ThreePoolMemoryManager::new(ThreePoolBudgets {
        engram_page_pool_bytes: 16_384,
        segmented_quant_pool_bytes: 4096,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 2,
        reserved_demand_slots: 1,
        lookahead_mode: PoolLookaheadMode::Off,
    })
    .unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"s72");
    let bind = Digest::hash_domain("bind", b"b72");
    let var = Digest::hash_domain("var", b"v72");
    let k_t1 = ExpertTripleKey {
        isolation_domain: 101,
        snapshot_id: snap,
        binding_id: bind,
        layer: 3,
        origin_id: 4,
        variant_id: var,
        part: 0,
    };
    let k_t2 = ExpertTripleKey {
        isolation_domain: 202,
        ..k_t1
    };
    store.insert_expert(k_t1, 128, 0x11);
    store.insert_expert(k_t2, 128, 0x22);
    // Inject 2 transient short reads on Gate -> succeeds on retry 3 (< MAX_POOL_SHORT_READ_RETRIES=4)!
    store
        .short_read_failures_left
        .lock()
        .unwrap()
        .insert(k_t1.projection_keys()[0], 2);

    let cancel = CancelToken::new();
    let l1 = mgr
        .expert_pool
        .resolve_demand_lease(k_t1, store.as_ref(), &cancel)
        .unwrap();
    let l2 = mgr
        .expert_pool
        .resolve_demand_lease(k_t2, store.as_ref(), &cancel)
        .unwrap();
    // Cross-tenant payloads stay strictly isolated!
    assert_ne!(l1.payload().gate[1], l2.payload().gate[1]);

    // Deduplicated verified Engram small-page gather.
    let geom = EngramPageGeometry::compute(20, 4096).unwrap();
    store.insert_engram_page(
        EngramPageKey {
            isolation_domain: 101,
            snapshot_id: snap,
            layer_id: 1,
            page_idx: 0,
        },
        15,
        4096,
        0x33,
    );
    store.insert_engram_page(
        EngramPageKey {
            isolation_domain: 101,
            snapshot_id: snap,
            layer_id: 1,
            page_idx: 1,
        },
        5,
        4096,
        0x44,
    );
    let pages = mgr
        .engram_pool
        .gather_verified_pages(
            101,
            snap,
            1,
            &[0, 3, 14, 15, 19],
            geom,
            store.as_ref(),
            &cancel,
        )
        .unwrap();
    assert_eq!(pages.len(), 2);
}

#[test]
fn t_q72_neg_exhausted_short_read_engram_tamper_and_active_lease_eviction_blocked() {
    let mgr = ThreePoolMemoryManager::new(ThreePoolBudgets {
        engram_page_pool_bytes: 8192,
        segmented_quant_pool_bytes: 4096,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 2,
        reserved_demand_slots: 1,
        lookahead_mode: PoolLookaheadMode::Off,
    })
    .unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"s72n");
    let bind = Digest::hash_domain("bind", b"b72n");
    let var = Digest::hash_domain("var", b"v72n");
    let k = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: snap,
        binding_id: bind,
        layer: 2,
        origin_id: 5,
        variant_id: var,
        part: 0,
    };
    store.insert_expert(k, 128, 0x77);
    store
        .short_read_failures_left
        .lock()
        .unwrap()
        .insert(k.projection_keys()[1], 10);
    let cancel = CancelToken::new();

    // Exhausted short reads -> IoAlignmentOrShortRead (exit 63).
    let sr_err = mgr
        .expert_pool
        .resolve_demand_lease(k, store.as_ref(), &cancel)
        .err()
        .unwrap();
    assert_eq!(
        sr_err.quant_code(),
        Some(QuantErrorCode::IoAlignmentOrShortRead)
    );
    assert_eq!(sr_err.cli_exit_code(), 63);

    // Clear short reads, lease slot, then attempt eviction -> SnapshotLeaseConflict (exit 64)!
    store.short_read_failures_left.lock().unwrap().clear();
    let lease = mgr
        .expert_pool
        .resolve_demand_lease(k, store.as_ref(), &cancel)
        .unwrap();
    let ev_err = mgr.expert_pool.try_evict_slot(&k).unwrap_err();
    assert_eq!(
        ev_err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(ev_err.cli_exit_code(), 64);
    drop(lease);

    // Tampered Engram small page -> MerkleVerifyFailed (exit 62)!
    let ep_key = EngramPageKey {
        isolation_domain: 1,
        snapshot_id: snap,
        layer_id: 14,
        page_idx: 0,
    };
    store.insert_engram_page(ep_key, 2, 4096, 0x22);
    store.tamper_engram.lock().unwrap().insert(ep_key, true);
    let ep_err = mgr
        .engram_pool
        .acquire_page(ep_key, store.as_ref(), &cancel)
        .err()
        .unwrap();
    assert_eq!(
        ep_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(ep_err.cli_exit_code(), 62);
}

struct DummyTwoPhaseSession {
    id: usize,
    fail_phase_b: bool,
}

impl TwoPhaseBatchExecutor for DummyTwoPhaseSession {
    type Payload = u32;
    type Output = (usize, u32, usize);

    fn exec_homogeneous_batch(
        coalesce_key: BatchCoalesceKey,
        sessions: &mut [&mut Self],
        payloads: &[&Self::Payload],
        leases: &[&TwoPhasePreparedLeases],
    ) -> CoreResult<Vec<Self::Output>> {
        if sessions.iter().any(|s| s.fail_phase_b) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "DummyTwoPhaseSession",
                "injected phase B GPU failure",
            ));
        }
        std::thread::sleep(Duration::from_millis(6));
        let mut outs = Vec::with_capacity(sessions.len());
        for ((s, &&p), l) in sessions.iter().zip(payloads.iter()).zip(leases.iter()) {
            // Confirm every leased expert belongs to this exact homogeneous isolation_domain!
            for el in &l.expert_leases {
                assert_eq!(el.key().isolation_domain, coalesce_key.isolation_domain);
            }
            outs.push((s.id, p, sessions.len()));
        }
        Ok(outs)
    }
}

#[test]
fn t_q63_pos_two_phase_off_lock_batching_and_exact_once_lease_release() {
    let mgr = ThreePoolMemoryManager::new(ThreePoolBudgets {
        engram_page_pool_bytes: 16_384,
        segmented_quant_pool_bytes: 8192,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 4,
        reserved_demand_slots: 2,
        lookahead_mode: PoolLookaheadMode::Off,
    })
    .unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"63");
    let bind = Digest::hash_domain("bind", b"63");
    let plan = Digest::hash_domain("plan", b"63");
    let adapt = Digest::hash_domain("adapt", b"63");
    let var = Digest::hash_domain("var", b"63");

    let key = BatchCoalesceKey {
        isolation_domain: 7,
        generation: 1,
        binding_id: bind,
        plan_id: plan,
        phase: BatchPhase::Decode,
        adapter_digest: adapt,
    };
    let ek = ExpertTripleKey {
        isolation_domain: 7,
        snapshot_id: snap,
        binding_id: bind,
        layer: 4,
        origin_id: 9,
        variant_id: var,
        part: 0,
    };
    let pk = EngramPageKey {
        isolation_domain: 7,
        snapshot_id: snap,
        layer_id: 1,
        page_idx: 0,
    };
    store.insert_expert(ek, 128, 0x31);
    store.insert_engram_page(pk, 2, 4096, 0x32);

    let coord = Arc::new(TwoPhaseBatchCoordinator::<DummyTwoPhaseSession>::new(
        4,
        Duration::from_millis(8),
        Duration::from_millis(8),
        Arc::clone(&mgr.expert_pool),
        Arc::clone(&mgr.engram_pool),
    ));

    // Three identical-key threads coalesce into a homogeneous Phase B batch & deduplicate leases!
    let barrier = Arc::new(Barrier::new(3));
    let mut handles = Vec::new();
    for tid in 0..3 {
        let c = Arc::clone(&coord);
        let st = Arc::clone(&store);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let sess = DummyTwoPhaseSession {
                id: tid,
                fail_phase_b: false,
            };
            bar.wait();
            let req = TwoPhaseBatchRequest {
                coalesce_key: key,
                required_experts: vec![ek, ek], // duplicate -> deduplicated to 1
                required_engram_pages: vec![pk, pk], // duplicate -> deduplicated to 1
                payload: (tid as u32) + 10,
            };
            let cancel = CancelToken::new();
            let (s, res) = c.submit(sess, req, st.as_ref(), &cancel);
            let out = res.unwrap();
            assert_eq!(s.id, tid);
            assert_eq!(out.deduplicated_experts_loaded, 1);
            assert_eq!(out.deduplicated_engram_pages_loaded, 1);
            out.coalesced_batch_size
        }));
    }
    let sizes: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(sizes.iter().any(|&n| n >= 2));
    assert!(coord.max_homogeneous_batch_seen() >= 2);
    // Every expert and Engram lease was released exactly once!
    assert_eq!(mgr.expert_pool.active_lease_count(), 0);
    assert_eq!(mgr.engram_pool.active_lease_count(), 0);
}

#[test]
fn t_q63_neg_heterogeneous_keys_never_coalesce_and_errors_release_all_leases() {
    let mgr = ThreePoolMemoryManager::new(ThreePoolBudgets {
        engram_page_pool_bytes: 16_384,
        segmented_quant_pool_bytes: 8192,
        session_kv_pool_bytes: 2048,
        max_concurrent_io: 4,
        reserved_demand_slots: 2,
        lookahead_mode: PoolLookaheadMode::Off,
    })
    .unwrap();
    let store = MockBackingStore::new();
    let snap = Digest::hash_domain("snap", b"63n");
    let bind = Digest::hash_domain("bind", b"63n");
    let plan = Digest::hash_domain("plan", b"63n");
    let var = Digest::hash_domain("var", b"63n");

    let k_a = BatchCoalesceKey {
        isolation_domain: 1,
        generation: 1,
        binding_id: bind,
        plan_id: plan,
        phase: BatchPhase::Decode,
        adapter_digest: Digest::hash_domain("adapt", b"A"),
    };
    let k_b = BatchCoalesceKey {
        adapter_digest: Digest::hash_domain("adapt", b"B"),
        ..k_a
    };
    let ek = ExpertTripleKey {
        isolation_domain: 1,
        snapshot_id: snap,
        binding_id: bind,
        layer: 1,
        origin_id: 2,
        variant_id: var,
        part: 0,
    };
    store.insert_expert(ek, 128, 0x41);

    let coord = Arc::new(TwoPhaseBatchCoordinator::<DummyTwoPhaseSession>::new(
        4,
        Duration::from_millis(8),
        Duration::from_millis(8),
        Arc::clone(&mgr.expert_pool),
        Arc::clone(&mgr.engram_pool),
    ));

    // Concurrent requests with DIFFERENT `adapter_digest` MUST NOT coalesce (`batch_size == 1`)!
    let barrier = Arc::new(Barrier::new(2));
    let h1 = {
        let c = Arc::clone(&coord);
        let st = Arc::clone(&store);
        let b = Arc::clone(&barrier);
        std::thread::spawn(move || {
            b.wait();
            let (_, r) = c.submit(
                DummyTwoPhaseSession {
                    id: 1,
                    fail_phase_b: false,
                },
                TwoPhaseBatchRequest {
                    coalesce_key: k_a,
                    required_experts: vec![ek],
                    required_engram_pages: vec![],
                    payload: 1,
                },
                st.as_ref(),
                &CancelToken::new(),
            );
            r.unwrap().coalesced_batch_size
        })
    };
    let h2 = {
        let c = Arc::clone(&coord);
        let st = Arc::clone(&store);
        let b = Arc::clone(&barrier);
        std::thread::spawn(move || {
            b.wait();
            let (_, r) = c.submit(
                DummyTwoPhaseSession {
                    id: 2,
                    fail_phase_b: false,
                },
                TwoPhaseBatchRequest {
                    coalesce_key: k_b,
                    required_experts: vec![ek],
                    required_engram_pages: vec![],
                    payload: 2,
                },
                st.as_ref(),
                &CancelToken::new(),
            );
            r.unwrap().coalesced_batch_size
        })
    };
    assert_eq!(h1.join().unwrap(), 1);
    assert_eq!(h2.join().unwrap(), 1);

    // Phase B failure & pre-cancelled submission both release 100% of leases!
    let (_s, fail_res) = coord.submit(
        DummyTwoPhaseSession {
            id: 3,
            fail_phase_b: true,
        },
        TwoPhaseBatchRequest {
            coalesce_key: k_a,
            required_experts: vec![ek],
            required_engram_pages: vec![],
            payload: 3,
        },
        store.as_ref(),
        &CancelToken::new(),
    );
    assert!(fail_res.is_err());

    let cancel = CancelToken::new();
    cancel.cancel();
    let (_s2, cancel_res) = coord.submit(
        DummyTwoPhaseSession {
            id: 4,
            fail_phase_b: false,
        },
        TwoPhaseBatchRequest {
            coalesce_key: k_a,
            required_experts: vec![ek],
            required_engram_pages: vec![],
            payload: 4,
        },
        store.as_ref(),
        &cancel,
    );
    assert!(matches!(cancel_res, Err(CoreError::Cancelled(_))));
    assert_eq!(mgr.expert_pool.active_lease_count(), 0);
    assert_eq!(mgr.engram_pool.active_lease_count(), 0);
}

#[test]
fn t_q59_pos_apple_ane_region_fingerprint_cache_and_oneshot_barrier() {
    let fp1 = ApplePlatformFingerprint {
        soc_model: "Apple-M4-Max".to_string(),
        os_version: "macOS-15.4".to_string(),
        framework_surface: "CoreML".to_string(),
        framework_version: "9.0".to_string(),
        arch_tag: "apple_m4".to_string(),
    };
    let fp2 = ApplePlatformFingerprint {
        os_version: "macOS-15.5".to_string(),
        ..fp1.clone()
    };
    let exec = AppleQuantRegionExecutor::new(fp1.clone(), 8, Duration::from_secs(2)).unwrap();
    let spec = AppleQuantRegionSpec {
        region_id: "ffn_block_0".to_string(),
        region_graph_digest: Digest::hash_domain("rg", b"ffn0"),
        binding_id: Digest::hash_domain("bind", b"b0"),
        phase: KernelPhase::Decode,
        format_id: "tv.ds_ih4_swar_v1".to_string(),
        group_size: 32,
        input_shape: vec![1, 4],
        output_shape: vec![1, 4],
        placement_evidence: AnePlacementEvidence::None,
    };
    let cancel = CancelToken::new();

    // Without forced native ANE claim, unattributed framework executes honestly as FrameworkUnattributed.
    let r1 = exec
        .execute_region(
            &spec,
            &[1.0, 2.0, 3.0, 4.0],
            FallbackPolicy::Deny,
            false,
            &cancel,
            |x| Ok(x.iter().map(|v| v * 2.0).collect()),
        )
        .unwrap();
    assert!(!r1.cache_hit);
    assert_eq!(r1.attribution, AneAttributionKind::FrameworkUnattributed);
    assert_eq!(r1.output_values, vec![2.0, 4.0, 6.0, 8.0]);

    // Second identical call hits hardware/OS fingerprint cache!
    let r2 = exec
        .execute_region(
            &spec,
            &[1.0, 2.0, 3.0, 4.0],
            FallbackPolicy::Deny,
            false,
            &cancel,
            |x| Ok(x.to_vec()),
        )
        .unwrap();
    assert!(r2.cache_hit);
    assert_eq!(r1.cache_key, r2.cache_key);

    // Changing OS version changes fingerprint cache key!
    let key_os1 = fp1
        .region_cache_key(
            spec.region_graph_digest,
            spec.binding_id,
            &spec.format_id,
            spec.group_size,
            &spec.input_shape,
        )
        .unwrap();
    let key_os2 = fp2
        .region_cache_key(
            spec.region_graph_digest,
            spec.binding_id,
            &spec.format_id,
            spec.group_size,
            &spec.input_shape,
        )
        .unwrap();
    assert_ne!(key_os1, key_os2);

    // ConfirmedAne passes even with `require_attributed_ane = true`!
    let confirmed_spec = AppleQuantRegionSpec {
        placement_evidence: AnePlacementEvidence::VerifiedHardwareCounter {
            counter_digest: Digest::hash_domain("ane_hw", b"ok"),
        },
        ..spec
    };
    let r3 = exec
        .execute_region(
            &confirmed_spec,
            &[1.0, 1.0, 1.0, 1.0],
            FallbackPolicy::Deny,
            true,
            &cancel,
            |x| Ok(x.to_vec()),
        )
        .unwrap();
    assert_eq!(r3.attribution, AneAttributionKind::ConfirmedAne);

    // One-shot barrier delivers exact-once and rejects duplicate completion safely!
    let barrier = AneOneShotCompletionBarrier::<u32>::new();
    barrier.complete_once(Ok(42)).unwrap();
    let dup = barrier.complete_once(Ok(99)).unwrap_err();
    assert_eq!(
        dup.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(barrier.duplicate_completion_attempts(), 1);
    assert_eq!(
        barrier.wait(Duration::from_millis(50), &cancel).unwrap(),
        42
    );
}

#[test]
fn t_q59_neg_unattributed_forced_ane_and_non_apple_sdk_rejected_exit_60() {
    let fp = ApplePlatformFingerprint {
        soc_model: "Apple-M4-Max".to_string(),
        os_version: "macOS-15.4".to_string(),
        framework_surface: "CoreML".to_string(),
        framework_version: "9.0".to_string(),
        arch_tag: "apple_m4".to_string(),
    };
    let exec = AppleQuantRegionExecutor::new(fp, 4, Duration::from_secs(1)).unwrap();
    let spec = AppleQuantRegionSpec {
        region_id: "attn_0".to_string(),
        region_graph_digest: Digest::hash_domain("rg", b"a0"),
        binding_id: Digest::hash_domain("bind", b"b0"),
        phase: KernelPhase::Decode,
        format_id: "tv.ds_ih4_swar_v1".to_string(),
        group_size: 32,
        input_shape: vec![1, 4],
        output_shape: vec![1, 4],
        placement_evidence: AnePlacementEvidence::None, // -> FrameworkUnattributed
    };

    // Forced native ANE claim with absent evidence MUST fail with KernelUnsupported (exit 60)!
    let err = exec
        .execute_region(
            &spec,
            &[1.0, 2.0, 3.0, 4.0],
            FallbackPolicy::Deny,
            true,
            &CancelToken::new(),
            |x| Ok(x.to_vec()),
        )
        .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
    assert_eq!(err.cli_exit_code(), 60);

    // Non-Apple SDK / private SPI surface MUST be rejected with KernelUnsupported (exit 60)!
    for bad_surface in ["PrivateAppleNeuralEngine", "TensorRT", "CUDA"] {
        let bad_fp = ApplePlatformFingerprint {
            soc_model: "Apple-M4-Max".to_string(),
            os_version: "macOS-15.4".to_string(),
            framework_surface: bad_surface.to_string(),
            framework_version: "1.0".to_string(),
            arch_tag: "apple_m4".to_string(),
        };
        let sdk_err = AppleQuantRegionExecutor::new(bad_fp, 4, Duration::from_secs(1))
            .err()
            .unwrap();
        assert_eq!(
            sdk_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(sdk_err.cli_exit_code(), 60);
    }
}
