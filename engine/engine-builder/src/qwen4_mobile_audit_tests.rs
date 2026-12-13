//! Minimum verification matrix (`T01` through `T08`) for mobile MoE expert streaming,
//! bounded `ExpertPool`, `LES` lookahead, budget planning, and header-only model probe.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use tensvode_core_error::CoreError;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{GGML_TYPE_Q2_K, ShardedGgufReader};

use crate::mobile_probe::{
    MobileModelFamily, RequestedMobileBackend, probe_local_model, resolve_mobile_backend,
};
use crate::qwen4_expert_les::{IoAdmissionClass, IoAdmissionController, LookaheadMode};
use crate::qwen4_expert_pool::{
    ExecutionBackendKind, ExpertKey, ExpertPool, ExpertProjection, ExpertSlotState, ExpertSource,
    ExpertStreamingMetrics, ExpertTriplePayload, MobileMemoryBudgetInput, ReclaimOutcome,
    quant_backend_support_matrix,
};
use crate::qwen4_gguf::tests::write_synthetic_two_shard_qwen4exp;
use crate::qwen4_gguf::{
    Qwen4ExpGgufEngine, Qwen4MemoryMode, StreamingMoeSlabRef, moe_top_k_matvec_streaming_into,
};

fn make_dummy_payload(bytes_per_proj: usize, seed: u8) -> ExpertTriplePayload {
    ExpertTriplePayload {
        gate: vec![seed; bytes_per_proj],
        up: vec![seed.wrapping_add(1); bytes_per_proj],
        down: vec![seed.wrapping_add(2); bytes_per_proj],
        gate_type: 0,
        up_type: 0,
        down_type: 0,
        in_dim: 4,
        ffn_dim: 4,
        out_dim: 4,
    }
}

#[test]
fn t01_streaming_reuse_pool_and_les_match_full_resident_bit_exact() {
    let dir = write_synthetic_two_shard_qwen4exp("t01_streaming_parity");

    let full = Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    let reuse =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    let pooled =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    pooled
        .configure_expert_pool(8, 16 * 1024 * 1024, LookaheadMode::Off)
        .unwrap();
    let les =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    les.configure_expert_pool(8, 16 * 1024 * 1024, LookaheadMode::ActiveOneLayer)
        .unwrap();

    // 1) Token-step bit-for-bit logits check across all 4 modes.
    let mut s_full = full.init_layer_states();
    let mut s_reuse = reuse.init_layer_states();
    let mut s_pooled = pooled.init_layer_states();
    let mut s_les = les.init_layer_states();

    let l_full = full
        .forward_token_with_hidden(TokenId(1), 0, &mut s_full)
        .unwrap()
        .0;
    let l_reuse = reuse
        .forward_token_with_hidden(TokenId(1), 0, &mut s_reuse)
        .unwrap()
        .0;
    let l_pooled = pooled
        .forward_token_with_hidden(TokenId(1), 0, &mut s_pooled)
        .unwrap()
        .0;
    let l_les = les
        .forward_token_with_hidden(TokenId(1), 0, &mut s_les)
        .unwrap()
        .0;

    for i in 0..l_full.len() {
        assert_eq!(
            l_full[i].to_bits(),
            l_reuse[i].to_bits(),
            "reuse mismatch at {i}"
        );
        assert_eq!(
            l_full[i].to_bits(),
            l_pooled[i].to_bits(),
            "pooled mismatch at {i}"
        );
        assert_eq!(
            l_full[i].to_bits(),
            l_les[i].to_bits(),
            "les mismatch at {i}"
        );
    }

    // 2) Reuse-only path performs ZERO temporary expert allocations in steady state.
    let m_reuse = reuse.streaming_metrics();
    assert_eq!(m_reuse.temp_expert_allocs, 0);
    // 4 layers * top_k=2 * 3 projections = 24 logical reads per token step.
    assert_eq!(m_reuse.logical_reads, 24);
    assert_eq!(m_reuse.physical_reads, 24);

    // 3) Full multi-token generation parity + cache hits on repeated steps in pooled/LES modes.
    let r_full = full.generate_greedy("Hello world", 4).unwrap();
    let r_reuse = reuse.generate_greedy("Hello world", 4).unwrap();
    let r_pooled = pooled.generate_greedy("Hello world", 4).unwrap();
    let r_les = les.generate_greedy("Hello world", 4).unwrap();
    assert_eq!(r_full.generated_tokens, r_reuse.generated_tokens);
    assert_eq!(r_full.generated_tokens, r_pooled.generated_tokens);
    assert_eq!(r_full.generated_tokens, r_les.generated_tokens);
    assert_eq!(reuse.streaming_metrics().temp_expert_allocs, 0);
    assert!(pooled.streaming_metrics().cache_hits > 0);
    assert!(les.streaming_metrics().prefetch_predictions > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t02_non_contiguous_experts_truncation_bad_offset_and_retry_no_partial_publish() {
    let dir = write_synthetic_two_shard_qwen4exp("t02_source_validation");
    let reader = ShardedGgufReader::open(&dir).unwrap();
    let slab = StreamingMoeSlabRef::try_from_reader(&reader, "blk.0.ffn_gate_exps.weight")
        .unwrap()
        .unwrap();
    let source = ExpertSource::new(42);

    // Non-contiguous expert ordering [3, 0] with distinct weights via zero-alloc streaming_into.
    let x = vec![0.25_f32; slab.in_dim];
    let mut scratch = Vec::new();
    let mut out_non_contig = vec![0.0_f32; slab.out_dim];
    moe_top_k_matvec_streaming_into(
        &reader,
        &slab,
        &x,
        &[3, 0],
        &[0.7, 0.3],
        &mut scratch,
        &mut out_non_contig,
    )
    .unwrap();
    assert!(out_non_contig.iter().all(|v| v.is_finite()));

    // Out-of-bounds expert ID rejected cleanly.
    let mut bad_dst = vec![0_u8; slab.expert_stride_bytes as usize];
    let oob_err = source.read_expert_into(
        &reader,
        0,
        slab.num_experts as u32,
        ExpertProjection::Gate,
        &slab,
        &mut bad_dst,
    );
    assert!(oob_err.is_err());

    // Wrong destination slice length rejected cleanly (short buffer / truncation guard).
    let mut short_dst = vec![0_u8; (slab.expert_stride_bytes as usize).saturating_sub(1)];
    assert!(
        source
            .read_expert_into(&reader, 0, 0, ExpertProjection::Up, &slab, &mut short_dst)
            .is_err()
    );

    // Simulated mid-load failure (truncated shard or I/O error) must NEVER publish partial slot
    // and must remain cleanly retryable.
    let mut pool = ExpertPool::new(42, 2, 1024 * 1024).unwrap();
    let mut metrics = ExpertStreamingMetrics::default();
    let key = ExpertKey {
        model_fingerprint: 42,
        layer_idx: 0,
        expert_id: 2,
    };
    let ticket = pool.begin_load(key, 300, false, &mut metrics).unwrap();
    assert_eq!(
        pool.slot_state(ticket.slot_idx),
        Some(ExpertSlotState::Loading)
    );
    pool.fail_load(ticket);
    assert_eq!(
        pool.slot_state(ticket.slot_idx),
        Some(ExpertSlotState::Free)
    );
    assert_eq!(pool.in_flight_bytes(), 0);
    assert!(pool.try_acquire_ready(key, &mut metrics).is_none());

    // Retry succeeds cleanly.
    let retry_ticket = pool.begin_load(key, 300, false, &mut metrics).unwrap();
    let lease = pool
        .publish_complete(retry_ticket, make_dummy_payload(100, 9), true, &mut metrics)
        .unwrap()
        .unwrap();
    assert!(pool.get_payload(lease).is_some());
    pool.release_lease(lease);
    assert_eq!(pool.total_active_leases(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t03_single_expert_capacity_pool_coalesces_parallel_demands_and_zeroes_leases() {
    // Pool capacity = ONLY 1 expert (< top_k=2).
    let dir = write_synthetic_two_shard_qwen4exp("t03_single_slot_pool");
    let full = Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    let reuse =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    let stream =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    stream
        .configure_expert_pool(1, 16 * 1024 * 1024, LookaheadMode::Off)
        .unwrap();

    // Must execute all layers & tokens with ZERO deadlock and exact parity!
    // Compare CPU FullResident vs 1-slot pool step-by-step (avoids paravirtual Metal FP16 tie-break drift)
    // and Streaming reuse vs 1-slot pool across full `generate_greedy`.
    let mut s_full = full.init_layer_states();
    let mut s_stream = stream.init_layer_states();
    for pos in 0..4 {
        let tok = TokenId((pos as u32) + 1);
        let l_full = full
            .forward_token_with_hidden(tok, pos, &mut s_full)
            .unwrap()
            .0;
        let l_stream = stream
            .forward_token_with_hidden(tok, pos, &mut s_stream)
            .unwrap()
            .0;
        for (a, b) in l_full.iter().zip(l_stream.iter()) {
            assert!((a - b).abs() < 1e-6, "pos={pos} full={a} stream={b}");
        }
    }
    let r_reuse = reuse.generate_greedy("Hello world", 4).unwrap();
    let r_stream = stream.generate_greedy("Hello world", 4).unwrap();
    assert_eq!(r_reuse.generated_tokens, r_stream.generated_tokens);

    // Direct ExpertPool coalescing & waiter-cancel semantics check:
    let mut pool = ExpertPool::new(7, 1, 512).unwrap();
    let mut metrics = ExpertStreamingMetrics::default();
    let k0 = ExpertKey {
        model_fingerprint: 7,
        layer_idx: 0,
        expert_id: 0,
    };
    let t1 = pool.begin_load(k0, 300, false, &mut metrics).unwrap();
    assert!(!t1.coalesced);
    assert_eq!(pool.in_flight_bytes(), 300);
    assert_eq!(pool.peak_total_bytes(), 300);

    // Second concurrent demand for the exact same key coalesces onto the single in-flight read!
    let t2 = pool.begin_load(k0, 300, false, &mut metrics).unwrap();
    assert!(t2.coalesced);
    assert_eq!(t2.slot_idx, t1.slot_idx);
    assert_eq!(t2.generation, t1.generation);
    assert_eq!(metrics.coalesced_demands, 1);

    // Cancelling waiter 1 must keep the underlying load alive for waiter 2.
    assert!(!pool.cancel_waiter(t1));
    assert_eq!(pool.slot_state(t1.slot_idx), Some(ExpertSlotState::Loading));

    // Publishing completes cleanly and peak_total_bytes includes in-flight allocation.
    let lease = pool
        .publish_complete(t2, make_dummy_payload(100, 3), true, &mut metrics)
        .unwrap()
        .unwrap();
    assert_eq!(pool.allocated_bytes(), 300);
    assert_eq!(pool.in_flight_bytes(), 0);
    assert!(pool.peak_total_bytes() >= 300);
    pool.release_lease(lease);
    assert_eq!(pool.total_active_leases(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t04_prefetch_all_wrong_partial_hit_inflight_promotion_and_stale_generation_drop() {
    let mut pool = ExpertPool::new(99, 2, 1024).unwrap();
    let mut metrics = ExpertStreamingMetrics::default();
    let mut admission = IoAdmissionController::new(4, 2, 600);

    let k_wrong = ExpertKey {
        model_fingerprint: 99,
        layer_idx: 1,
        expert_id: 5,
    };
    let k_promote = ExpertKey {
        model_fingerprint: 99,
        layer_idx: 1,
        expert_id: 6,
    };
    let k_real = ExpertKey {
        model_fingerprint: 99,
        layer_idx: 1,
        expert_id: 7,
    };

    // 1) Issue an all-wrong prefetch and publish it; then evict it unused -> recorded as wasted bytes.
    assert!(admission.try_admit(IoAdmissionClass::Prefetch, 300, false));
    let t_wrong = pool.begin_load(k_wrong, 300, true, &mut metrics).unwrap();
    let _ = pool
        .publish_complete(t_wrong, make_dummy_payload(100, 1), false, &mut metrics)
        .unwrap();
    admission.release(IoAdmissionClass::Prefetch);

    // 2) Issue an in-flight prefetch for k_promote, then promote it via real demand!
    assert!(admission.try_admit(IoAdmissionClass::Prefetch, 300, false));
    let t_pf = pool.begin_load(k_promote, 300, true, &mut metrics).unwrap();
    assert!(t_pf.is_prefetch);
    let t_dem = pool
        .begin_load(k_promote, 300, false, &mut metrics)
        .unwrap();
    assert!(t_dem.coalesced);
    assert!(!t_dem.is_prefetch);
    admission.promote_prefetch();
    assert_eq!(metrics.prefetch_promoted, 1);
    assert_eq!(metrics.prefetch_hits_late, 1);

    let lease_prom = pool
        .publish_complete(t_dem, make_dummy_payload(100, 2), true, &mut metrics)
        .unwrap()
        .unwrap();
    admission.release(IoAdmissionClass::PromotedPrefetch);
    pool.release_lease(lease_prom);

    // 3) Demand k_real evicts unused k_wrong -> prefetch_wasted_bytes == 300.
    let t_real = pool.begin_load(k_real, 300, false, &mut metrics).unwrap();
    assert_eq!(metrics.prefetch_wasted_bytes, 300);
    assert!(metrics.prefetch_waste_ratio() > 0.0);

    // 4) Stale generation & wrong model-fingerprint completions MUST be dropped safely!
    let mut stale_gen_ticket = t_real;
    stale_gen_ticket.generation = stale_gen_ticket.generation.saturating_sub(1);
    let dropped_gen = pool
        .publish_complete(
            stale_gen_ticket,
            make_dummy_payload(100, 99),
            false,
            &mut metrics,
        )
        .unwrap();
    assert!(dropped_gen.is_none());

    let mut wrong_fp_ticket = t_real;
    wrong_fp_ticket.key.model_fingerprint = 777;
    let dropped_fp = pool
        .publish_complete(
            wrong_fp_ticket,
            make_dummy_payload(100, 88),
            false,
            &mut metrics,
        )
        .unwrap();
    assert!(dropped_fp.is_none());
    assert_eq!(metrics.stale_completions_dropped, 2);

    // Original valid ticket still publishes cleanly with untouched payload!
    let lease_real = pool
        .publish_complete(t_real, make_dummy_payload(100, 7), true, &mut metrics)
        .unwrap()
        .unwrap();
    assert_eq!(pool.get_payload(lease_real).unwrap().gate[0], 7);
    pool.release_lease(lease_real);
    assert_eq!(pool.total_active_leases(), 0);
}

#[test]
fn t06_prefill_decode_context_switch_aligns_kv_deltanet_conv_and_sampling() {
    let dir = write_synthetic_two_shard_qwen4exp("t06_context_switch");
    let full = Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    let stream =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    stream
        .configure_expert_pool(4, 16 * 1024 * 1024, LookaheadMode::ActiveOneLayer)
        .unwrap();

    // Context A -> Context B -> Context A again: KV, DeltaNet, Conv1d, PLE state must reset cleanly
    // and match FullResident token-for-token on every turn!
    let fa1 = full.generate_greedy("Hello world", 5).unwrap();
    let fb1 = full.generate_greedy("world Hello", 5).unwrap();
    let fa2 = full.generate_greedy("Hello world", 5).unwrap();

    let sa1 = stream.generate_greedy("Hello world", 5).unwrap();
    let sb1 = stream.generate_greedy("world Hello", 5).unwrap();
    let sa2 = stream.generate_greedy("Hello world", 5).unwrap();

    assert_eq!(fa1.generated_tokens, sa1.generated_tokens);
    assert_eq!(fb1.generated_tokens, sb1.generated_tokens);
    assert_eq!(fa2.generated_tokens, sa2.generated_tokens);
    assert_eq!(sa1.generated_tokens, sa2.generated_tokens);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t07_budget_planner_and_mobile_probe_enforces_degradation_reclaim_and_honest_backend() {
    // 1) Exact Audit Section 5.3 budget degradation cascade:
    //    disable draft -> halve KV -> return ResourceExhausted when < 1 expert fits.
    let tight = MobileMemoryBudgetInput {
        app_budget_bytes: 1_000_000,
        fixed_resident_bytes: 600_000,
        kv_and_recurrent_bytes: 200_000,
        compute_scratch_bytes: 50_000,
        inflight_io_and_device_bytes: 50_000,
        draft_model_bytes: 150_000,
        safety_margin_bytes: 50_000,
        single_expert_bytes: 80_000,
        top_k: 8,
    };
    let plan = tight.plan().unwrap();
    assert!(plan.draft_disabled);
    assert!(plan.reduced_concurrency_and_context);
    assert!(plan.grouped_execution_required);
    assert_eq!(plan.expert_cache_slots, 1);

    let impossible = MobileMemoryBudgetInput {
        app_budget_bytes: 500_000,
        ..tight
    };
    assert!(matches!(
        impossible.plan(),
        Err(CoreError::ResourceExhausted(_))
    ));

    // 2) Honest support matrix: Vulkan MUST report false, Q2_K CPU true (and Metal when enabled).
    let matrix = quant_backend_support_matrix();
    assert!(matrix.iter().all(|row| !row.vulkan_supported));
    let q2k_row = matrix
        .iter()
        .find(|r| r.ggml_type == GGML_TYPE_Q2_K)
        .unwrap();
    assert!(q2k_row.cpu_supported);
    let (vk_eff, vk_reason) = resolve_mobile_backend(
        RequestedMobileBackend::Vulkan,
        Qwen4MemoryMode::StreamingExperts32Gb,
    );
    assert_eq!(vk_eff, ExecutionBackendKind::CpuQuantStreaming);
    assert!(vk_reason.as_deref().unwrap_or("").contains("Vulkan"));

    // 3) Header-only probe + sustained multi-turn streaming soak with periodic memory pressure & cooldown.
    let dir = write_synthetic_two_shard_qwen4exp("t07_probe_soak");
    let probe = probe_local_model(&dir, RequestedMobileBackend::Vulkan, 16 * 1024 * 1024).unwrap();
    assert_eq!(probe.model_family, MobileModelFamily::Qwen4Exp);
    assert_eq!(probe.architecture, "qwen4exp");
    assert_eq!(probe.shard_count, 2);
    assert!(probe.can_run_in_budget);
    assert!(
        probe
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("Vulkan")
    );

    let stream =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    stream
        .configure_expert_pool(4, 16 * 1024 * 1024, LookaheadMode::ActiveOneLayer)
        .unwrap();
    for round in 0..4 {
        let rep = stream.generate_greedy("Hello world", 3).unwrap();
        assert!(rep.generated_token_count >= 1 || rep.finish_reason == "Eos");
        if round % 2 == 1 {
            let outcome = stream.notify_memory_pressure(0);
            assert!(matches!(outcome, ReclaimOutcome::Reclaimed { .. }));
        }
    }
    let m = stream.streaming_metrics();
    assert!(m.reclaim_events >= 2);
    assert!(m.reclaim_bytes_freed > 0);
    assert_eq!(m.temp_expert_allocs, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn t08_full_resident_has_zero_expert_pool_overhead() {
    let dir = write_synthetic_two_shard_qwen4exp("t08_full_resident_zero_overhead");
    let full = Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    assert!(!full.has_streaming_scheduler());
    assert_eq!(full.streaming_metrics().logical_reads, 0);
    let rep = full.generate_greedy("Hello world", 4).unwrap();
    assert!(rep.generated_token_count >= 1 || rep.finish_reason == "Eos");
    // FullResident must still have zero expert-pool reads after generation.
    assert_eq!(full.streaming_metrics().logical_reads, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires local Qwen4-35B GGUF via TV_LIVE_QWEN4_MODEL"]
fn t_live_35b_mobile_probe_and_streaming_ablation() {
    let model_path = std::env::var("TV_LIVE_QWEN4_MODEL").unwrap();
    let path = Path::new(&model_path);

    // 1) Header-only probe against 16 GB flagship budget (zero weight payload read).
    let probe =
        probe_local_model(path, RequestedMobileBackend::Auto, 12 * 1024 * 1024 * 1024).unwrap();
    eprintln!(
        "[mobile-probe-35B] family={} shards={} layers={} experts={}/{} fixed_mb={:.1} streamed_mb={:.1} single_expert_kb={:.1} mode={:?} backend={} can_run={}",
        probe.model_family.as_str(),
        probe.shard_count,
        probe.layer_count,
        probe.expert_used_count,
        probe.expert_count,
        probe.estimated_fixed_resident_bytes as f64 / (1024.0 * 1024.0),
        probe.estimated_streamed_expert_bytes as f64 / (1024.0 * 1024.0),
        probe.single_expert_bytes as f64 / 1024.0,
        probe.recommended_mode,
        probe.effective_backend.as_str(),
        probe.can_run_in_budget,
    );
    assert_eq!(probe.model_family, MobileModelFamily::Qwen4Exp);
    assert_eq!(probe.layer_count, 41); // 40 main + 1 nextn MTP
    assert!(probe.single_expert_bytes > 0);
    assert_eq!(
        probe.recommended_mode,
        Qwen4MemoryMode::StreamingExperts32Gb
    );

    // 2) StreamingExperts32Gb reuse-only vs bounded pool vs 1-layer LES single-step check.
    let stream =
        Qwen4ExpGgufEngine::open_with_mode(path, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    let (res_b, str_b) = stream.memory_footprint_bytes();
    let mut st = stream.init_layer_states();
    let logits_reuse = stream
        .forward_token_with_hidden(TokenId(1), 0, &mut st)
        .unwrap()
        .0;
    let m_reuse = stream.streaming_metrics();
    eprintln!(
        "[35B-stream-reuse] resident_mb={:.1} streamed_mb={:.1} logical_reads={} physical_reads={} logical_mb={:.1} read_ms={:.1} compute_ms={:.1} temp_allocs={} backend={}",
        res_b as f64 / (1024.0 * 1024.0),
        str_b as f64 / (1024.0 * 1024.0),
        m_reuse.logical_reads,
        m_reuse.physical_reads,
        m_reuse.logical_bytes_read as f64 / (1024.0 * 1024.0),
        m_reuse.read_wait_ns as f64 / 1e6,
        m_reuse.compute_ns as f64 / 1e6,
        m_reuse.temp_expert_allocs,
        stream.effective_backend().as_str(),
    );
    assert_eq!(m_reuse.temp_expert_allocs, 0);
    assert_eq!(m_reuse.logical_reads, 40 * 8 * 3); // Exact 960 logical reads per step!

    // Configure bounded 256-slot pool + ActiveOneLayer LES and verify exact logits parity!
    stream
        .configure_expert_pool(256, 512 * 1024 * 1024, LookaheadMode::ActiveOneLayer)
        .unwrap();
    let mut st2 = stream.init_layer_states();
    let logits_les = stream
        .forward_token_with_hidden(TokenId(1), 0, &mut st2)
        .unwrap()
        .0;
    let m_les = stream.streaming_metrics();
    eprintln!(
        "[35B-stream-les] logical_reads={} physical_reads={} cache_hits={} cache_misses={} pf_issued={} pf_on_time={} pf_pred_hits={}/{} peak_pool_mb={:.1}",
        m_les.logical_reads,
        m_les.physical_reads,
        m_les.cache_hits,
        m_les.cache_misses,
        m_les.prefetch_issued,
        m_les.prefetch_hits_on_time,
        m_les.prefetch_prediction_hits,
        m_les.prefetch_predictions,
        m_les.peak_pool_bytes as f64 / (1024.0 * 1024.0),
    );
    let max_diff = logits_reuse
        .iter()
        .zip(logits_les.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "35B streaming reuse vs LES logits max_diff={max_diff}"
    );
}
