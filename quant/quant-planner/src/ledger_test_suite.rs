//! Test suite implementation for `Q23` (memory timeline ledger, 96 GiB golden counterexample,
//! UMA deduplication, independent multi-GPU ceilings, and DS V4.1 capacity accounting).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::*;

pub(crate) fn run_q23_pos() {
    // 1. Exact 96 GiB deterministic infeasible golden counterexample (V02, §8.3).
    assert_eq!(DS41_ROUTED_PROJECTIONS, 46_080);
    assert_eq!(DS41_ROUTED_SCALARS, 543_581_798_400);
    assert_eq!(COUNTEREXAMPLE_96GIB_TOTAL_GROUPS, 4_246_732_800);
    assert_eq!(COUNTEREXAMPLE_96GIB_BASE_BYTES, 76_441_190_400);
    assert_eq!(COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES, 7_644_119_040);
    assert_eq!(COUNTEREXAMPLE_96GIB_BITMAP_BYTES, 530_841_600);
    assert_eq!(COUNTEREXAMPLE_96GIB_RANK_BLOCKS, 8_294_400);
    assert_eq!(COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES, 33_177_600);
    assert_eq!(COUNTEREXAMPLE_96GIB_FIXED_BYTES, 18_436_147_119);
    assert_eq!(COUNTEREXAMPLE_96GIB_TOTAL_BYTES, 103_085_475_759);
    assert_eq!(COUNTEREXAMPLE_96GIB_CEILING_BYTES, 103_079_215_104);
    assert_eq!(COUNTEREXAMPLE_96GIB_DEFICIT_BYTES, 6_260_655);
    assert_eq!(
        COUNTEREXAMPLE_96GIB_TOTAL_BYTES - COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES,
        103_052_298_159
    );

    let (ceilings, ledger) = build_96gib_infeasible_counterexample();
    let report = ledger.evaluate(&ceilings).unwrap();
    assert!(!report.feasible);
    assert_eq!(report.max_deficit_bytes, 6_260_655);
    let uma0 = MemoryDomainId::uma0();
    let peak = report.domain_peaks.get(&uma0).unwrap();
    assert_eq!(peak.peak_live_bytes, 103_085_475_759);
    assert_eq!(peak.peak_required_bytes, 103_085_475_759);
    assert_eq!(peak.ceiling_bytes, 103_079_215_104);
    assert_eq!(peak.max_deficit_bytes, 6_260_655);
    assert!(!peak.feasible);

    let err = ledger.enforce(&ceilings).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(err.cli_exit_code(), 61);

    // 2. UMA shared physical buffer deduplication + allocation_id deduplication across phases.
    let uma_ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 16 * GIB,
        reserve_bytes: 2 * GIB,
    }];
    let mut uma_ledger = MemoryTimelineLedger::new();
    uma_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "weights_cpu_view".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 10 * GIB,
            phases: ExecutionPhase::ALL.to_vec(),
            shared_uma_physical_id: Some("phys_tvq_shard_0".to_string()),
            role: "resident_weights".to_string(),
        })
        .unwrap();
    uma_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "weights_metal_nocopy_view".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 10 * GIB,
            phases: vec![
                ExecutionPhase::PrefillPeak,
                ExecutionPhase::MultiSlotDecodePeak,
                ExecutionPhase::HotSwapDualResidentPeak,
            ],
            shared_uma_physical_id: Some("phys_tvq_shard_0".to_string()),
            role: "resident_weights".to_string(),
        })
        .unwrap();
    uma_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "kv_arena_1m".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 2 * GIB,
            phases: vec![
                ExecutionPhase::PrefillPeak,
                ExecutionPhase::MultiSlotDecodePeak,
            ],
            shared_uma_physical_id: None,
            role: "kv_cache".to_string(),
        })
        .unwrap();
    uma_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "kv_arena_1m".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 2 * GIB,
            phases: vec![
                ExecutionPhase::MultiSlotDecodePeak,
                ExecutionPhase::HotSwapDualResidentPeak,
            ],
            shared_uma_physical_id: None,
            role: "kv_cache".to_string(),
        })
        .unwrap();
    uma_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "staged_hot_swap_delta".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 2 * GIB,
            phases: vec![ExecutionPhase::HotSwapDualResidentPeak],
            shared_uma_physical_id: None,
            role: "hot_swap_staged".to_string(),
        })
        .unwrap();

    let uma_rep = uma_ledger.enforce(&uma_ceilings).unwrap();
    assert!(uma_rep.feasible);
    let prefill = uma_rep
        .phase_matrix
        .get(&(MemoryDomainId::uma0(), ExecutionPhase::PrefillPeak))
        .unwrap();
    assert_eq!(prefill.live_bytes, 12 * GIB);
    assert_eq!(prefill.deduplicated_bytes, 10 * GIB);
    let decode = uma_rep
        .phase_matrix
        .get(&(MemoryDomainId::uma0(), ExecutionPhase::MultiSlotDecodePeak))
        .unwrap();
    assert_eq!(decode.live_bytes, 12 * GIB);
    assert_eq!(decode.deduplicated_bytes, 12 * GIB);
    let hotswap = uma_rep
        .phase_matrix
        .get(&(
            MemoryDomainId::uma0(),
            ExecutionPhase::HotSwapDualResidentPeak,
        ))
        .unwrap();
    assert_eq!(hotswap.live_bytes, 14 * GIB);
    assert_eq!(hotswap.required_bytes, 16 * GIB);
    assert_eq!(hotswap.deficit_bytes, 0);

    // 3. DS V4.1 five-metric capacity accounting and Engram 16 KiB leaf hash table verification.
    let engram16 = Ds41EngramPageTier::Page16KiB.accounting();
    assert_eq!(engram16.rows_per_page, 62);
    assert_eq!(engram16.zero_tail_bytes_per_page, 16);
    assert_eq!(engram16.l1_pages, 6_193_648);
    assert_eq!(engram16.l14_pages, 6_193_818);
    assert_eq!(engram16.total_pages, 12_387_466);
    assert_eq!(engram16.ssd_padded_bytes, 202_956_242_944);
    assert_eq!(engram16.leaf_hash_table_bytes, 396_398_912);

    let engram4 = Ds41EngramPageTier::Page4KiB.accounting();
    assert_eq!(engram4.rows_per_page, 15);
    assert_eq!(engram4.total_pages, 51_201_525);
    assert_eq!(engram4.ssd_padded_bytes, 209_721_446_400);
    assert_eq!(engram4.leaf_hash_table_bytes, 1_638_448_800);

    assert_eq!(
        ds41_ideal_routed_bitstream_bytes(100, 100).unwrap(),
        67_947_724_800
    );
    assert_eq!(
        ds41_ideal_routed_bitstream_bytes(115, 100).unwrap(),
        78_139_883_520
    );

    let text_only = ds41_reference_capacity(
        Ds41FixedProfile::TextOnly,
        115,
        100,
        739_901_440,
        Ds41EngramPageTier::Page16KiB,
        true,
        true,
    )
    .unwrap();
    let text_mtp = ds41_reference_capacity(
        Ds41FixedProfile::TextPlusMtp,
        115,
        100,
        739_901_440,
        Ds41EngramPageTier::Page16KiB,
        true,
        true,
    )
    .unwrap();
    let full_mm = ds41_reference_capacity(
        Ds41FixedProfile::FullMultimodal,
        115,
        100,
        739_901_440,
        Ds41EngramPageTier::Page16KiB,
        true,
        true,
    )
    .unwrap();

    assert!(((text_only.resident_fixed_bytes as f64) / (GIB as f64) - 11.57).abs() < 0.01);
    assert!(((text_mtp.resident_fixed_bytes as f64) / (GIB as f64) - 16.60).abs() < 0.01);
    assert_eq!(full_mm.resident_fixed_bytes, 18_750_564_608);
    assert!(((full_mm.resident_fixed_bytes as f64) / (GIB as f64) - 17.46).abs() < 0.01);
    assert_eq!(full_mm.resident_aux_bytes, 396_398_912);
    assert!((full_mm.bpw_index - 1.15).abs() < 1e-12);
    assert!(full_mm.bpw_weights > full_mm.bpw_index);
    assert!(full_mm.bpw_package > full_mm.bpw_weights);
    assert_eq!(
        full_mm.total_package_bytes,
        full_mm.routed_weight_bytes
            + full_mm.resident_fixed_bytes
            + DS41_ENGRAM_16K_LEAF_HASH_BYTES
            + DS41_ENGRAM_16K_SSD_BYTES
    );
}

pub(crate) fn run_q23_neg() {
    // 1. 4x32 GiB multi-GPU refuses virtual 128 GiB pooling (cuda0=33 GiB fails even though others=10 GiB).
    let gpu_ceilings: Vec<MemoryDomainCeiling> = (0..4)
        .map(|i| MemoryDomainCeiling {
            domain: MemoryDomainId::cuda(i),
            ceiling_bytes: 32 * GIB,
            reserve_bytes: 0,
        })
        .collect();
    let mut gpu_ledger = MemoryTimelineLedger::new();
    for (idx, gibs) in [33_u64, 10, 10, 10].into_iter().enumerate() {
        gpu_ledger
            .add_allocation(MemoryAllocation {
                allocation_id: format!("ep4_shard_cuda{idx}"),
                domain: MemoryDomainId::cuda(idx as u32),
                bytes: gibs * GIB,
                phases: ExecutionPhase::ALL.to_vec(),
                shared_uma_physical_id: Some("cannot_pool_discrete_gpus".to_string()),
                role: "ep4_routed_experts".to_string(),
            })
            .unwrap();
    }
    let gpu_rep = gpu_ledger.evaluate(&gpu_ceilings).unwrap();
    assert!(!gpu_rep.feasible);
    assert_eq!(gpu_rep.worst_domain, Some(MemoryDomainId::cuda(0)));
    assert_eq!(gpu_rep.max_deficit_bytes, GIB);
    assert!(gpu_rep.domain_peaks[&MemoryDomainId::cuda(1)].feasible);
    assert!(gpu_rep.domain_peaks[&MemoryDomainId::cuda(2)].feasible);
    assert!(gpu_rep.domain_peaks[&MemoryDomainId::cuda(3)].feasible);
    let gpu_err = gpu_ledger.enforce(&gpu_ceilings).unwrap_err();
    assert_eq!(gpu_err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(gpu_err.cli_exit_code(), 61);

    // Non-UMA domain must never deduplicate by shared_uma_physical_id either.
    let mut discrete_dup = MemoryTimelineLedger::new();
    for view in ["view_a", "view_b"] {
        discrete_dup
            .add_allocation(MemoryAllocation {
                allocation_id: format!("cuda0_{view}"),
                domain: MemoryDomainId::cuda(0),
                bytes: 20 * GIB,
                phases: vec![ExecutionPhase::PrefillPeak],
                shared_uma_physical_id: Some("fake_uma_id".to_string()),
                role: "weights".to_string(),
            })
            .unwrap();
    }
    let discrete_err = discrete_dup.enforce(&gpu_ceilings).unwrap_err();
    assert_eq!(
        discrete_err.quant_code(),
        Some(QuantErrorCode::BudgetInfeasible)
    );

    // 2. Omitting or undersizing the 512-group u32 popcnt rank index fails validation (exit 56).
    let (ce_ceilings, ce_ledger) = build_96gib_infeasible_counterexample();
    let without_rank: Vec<MemoryAllocation> = ce_ledger
        .allocations()
        .iter()
        .filter(|a| a.role != ROLE_RESIDUAL_POPCNT)
        .cloned()
        .collect();
    let missing_rank_ledger = MemoryTimelineLedger::from_allocations(without_rank).unwrap();
    let rank_err = missing_rank_ledger.evaluate(&ce_ceilings).unwrap_err();
    assert_eq!(
        rank_err.quant_code(),
        Some(QuantErrorCode::ResidualChainBroken)
    );
    assert_eq!(rank_err.cli_exit_code(), 56);

    let mut undersized_rank: Vec<MemoryAllocation> = ce_ledger.allocations().to_vec();
    for alloc in &mut undersized_rank {
        if alloc.role == ROLE_RESIDUAL_POPCNT {
            alloc.bytes -= 4;
        }
    }
    let undersized_ledger = MemoryTimelineLedger::from_allocations(undersized_rank).unwrap();
    let under_err = undersized_ledger.evaluate(&ce_ceilings).unwrap_err();
    assert_eq!(
        under_err.quant_code(),
        Some(QuantErrorCode::ResidualChainBroken)
    );

    // 3. u64 arithmetic overflow is rejected (exit 52).
    let mut ovf_ledger = MemoryTimelineLedger::new();
    ovf_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "huge_a".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: u64::MAX - 16,
            phases: vec![ExecutionPhase::ColdLoad],
            shared_uma_physical_id: None,
            role: "weights".to_string(),
        })
        .unwrap();
    ovf_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "huge_b".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 64,
            phases: vec![ExecutionPhase::ColdLoad],
            shared_uma_physical_id: None,
            role: "weights".to_string(),
        })
        .unwrap();
    let ovf_err = ovf_ledger.evaluate(&ce_ceilings).unwrap_err();
    assert_eq!(ovf_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(ovf_err.cli_exit_code(), 52);

    // 4. Conflicting duplicate allocation_id rejected (exit 54).
    let mut conflict_ledger = MemoryTimelineLedger::new();
    conflict_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "dup_id".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 1024,
            phases: vec![ExecutionPhase::ColdLoad],
            shared_uma_physical_id: None,
            role: "weights".to_string(),
        })
        .unwrap();
    conflict_ledger
        .add_allocation(MemoryAllocation {
            allocation_id: "dup_id".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 2048,
            phases: vec![ExecutionPhase::ColdLoad],
            shared_uma_physical_id: None,
            role: "weights".to_string(),
        })
        .unwrap();
    let dup_err = conflict_ledger.evaluate(&ce_ceilings).unwrap_err();
    assert_eq!(dup_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(dup_err.cli_exit_code(), 54);
}
