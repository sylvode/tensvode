//! Unit tests for `tensvode-quant-residual` (`Q12`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use tensvode_quant_codec::{FloatFormat, cast_bits_to_f32_strict};

#[test]
fn t_q12_pos() {
    assert_eq!(RESIDUAL_OP_IDS[0].as_str(), "residual.fit.v1");
    assert_eq!(RESIDUAL_OP_IDS[1].as_str(), "residual.merge.v1");

    let cancel = CancelToken::new();

    // 1. Exact §5.2 hand-worked 3-stage binary sign example:
    //    master_w = [1.0, -3.0, 0.0, 4.0], G = 128
    //    -> 3-stage scales: 2.0, 1.5, 0.5
    //    -> first packed code bytes: 0x02, 0x07, 0x04
    //    -> 3-stage prefix recovers [1.0, -3.0, 0.0, 4.0] EXACTLY.
    let master_w = [1.0_f32, -3.0, 0.0, 4.0];
    let group_size = 128_usize;

    let base = quantize_bin1(&master_w, group_size).unwrap();
    let base_scale = cast_bits_to_f32_strict(
        u32::from(u16::from_le_bytes([
            base.scales_f16_le[0],
            base.scales_f16_le[1],
        ])),
        FloatFormat::Fp16,
    )
    .unwrap();
    assert_eq!(base_scale, 2.0_f32);
    assert_eq!(base.packed_bits.len(), 16);
    assert_eq!(base.packed_bits[0], 0x02);
    assert!(base.packed_bits[1..].iter().all(|&b| b == 0));

    let base_recon = decode_bin1(&base).unwrap();
    assert_eq!(base_recon, vec![2.0_f32, -2.0, 2.0, 2.0]);
    let base_digest = base_bin1_digest(&base);

    // 0-stage prefix returns base unchanged.
    let prefix0 = residual_merge_prefix(&base_recon, base_digest, &[], 0, 1, &cancel).unwrap();
    assert_eq!(prefix0, base_recon);

    // Stage 1 residual: [-1.0, -1.0, -2.0, 2.0] -> scale 1.5, first byte 0x07.
    let stage1 = residual_fit_stage(
        &master_w,
        &base_recon,
        base_digest,
        1,
        group_size,
        &[true],
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(stage1.stage_index, 1);
    assert_eq!(stage1.parent_digest, base_digest);
    assert_eq!(stage1.active_group_count, 1);
    assert_eq!(stage1.popcnt_rank_512, vec![0]);
    assert_eq!(stage1.group_bitmap, vec![0x01]);
    assert_eq!(
        cast_bits_to_f32_strict(
            u32::from(stage1.active_group_scales_f16[0]),
            FloatFormat::Fp16
        )
        .unwrap(),
        1.5_f32
    );
    assert_eq!(stage1.active_group_codes.len(), 16);
    assert_eq!(stage1.active_group_codes[0], 0x07);
    assert_eq!(stage1.auxiliary_index_bytes(), 1 + 4);

    let recon1 = residual_merge_prefix(
        &base_recon,
        base_digest,
        std::slice::from_ref(&stage1),
        0,
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(recon1, vec![0.5_f32, -3.5, 0.5, 3.5]);

    // Stage 2 residual: [0.5, 0.5, -0.5, 0.5] -> scale 0.5, first byte 0x04.
    let stage2 = residual_fit_stage(
        &master_w,
        &recon1,
        stage1.stage_digest,
        2,
        group_size,
        &[true],
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(stage2.stage_index, 2);
    assert_eq!(stage2.parent_digest, stage1.stage_digest);
    assert_eq!(
        cast_bits_to_f32_strict(
            u32::from(stage2.active_group_scales_f16[0]),
            FloatFormat::Fp16
        )
        .unwrap(),
        0.5_f32
    );
    assert_eq!(stage2.active_group_codes[0], 0x04);

    let recon2 = residual_merge_prefix(
        &base_recon,
        base_digest,
        &[stage1.clone(), stage2.clone()],
        0,
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(recon2, master_w.to_vec());

    // 2. O(1) popcnt_rank_512 lookup across >1,024 groups (1,539 groups -> 4 rank chunks, non-multiple of 8).
    let total_groups = 1_539_usize;
    let g_small = 4_usize;
    let total_elems = (total_groups - 1) * g_small + 3; // tail group has 3 valid elements
    let master_large: Vec<f32> = (0..total_elems)
        .map(|i| (((i as i32 * 29 + 7) % 31) - 15) as f32 * 0.25)
        .collect();
    let base_large = quantize_bin1(&master_large, g_small).unwrap();
    let base_large_recon = decode_bin1(&base_large).unwrap();
    let base_large_digest = base_bin1_digest(&base_large);

    let active_mask: Vec<bool> = (0..total_groups)
        .map(|g| g % 7 == 0 || g == 511 || g == 512 || g == 1023 || g == 1024 || g == 1538)
        .collect();
    let expected_active_total = active_mask.iter().filter(|&&b| b).count();

    let s1_large = residual_fit_stage(
        &master_large,
        &base_large_recon,
        base_large_digest,
        1,
        g_small,
        &active_mask,
        4,
        &cancel,
    )
    .unwrap();
    assert_eq!(s1_large.total_groups, total_groups);
    assert_eq!(s1_large.active_group_count, expected_active_total);
    assert_eq!(s1_large.popcnt_rank_512.len(), 4);
    assert_eq!(s1_large.group_bitmap.len(), total_groups.div_ceil(8));
    assert_eq!(
        s1_large.auxiliary_index_bytes(),
        (total_groups.div_ceil(8) + 4 * 4) as u64
    );
    assert_eq!(
        s1_large.auxiliary_index_bytes(),
        expected_auxiliary_index_bytes(total_groups as u64).unwrap()
    );

    // Exhaustively verify O(1) sparse lookup against linear prefix popcount for all 1,539 groups.
    let mut brute_slot = 0_usize;
    for (g, &is_active) in active_mask.iter().enumerate() {
        let got = lookup_sparse_group_slot(
            &s1_large.group_bitmap,
            &s1_large.popcnt_rank_512,
            total_groups,
            g,
        )
        .unwrap();
        if is_active {
            assert_eq!(got, Some(brute_slot), "slot mismatch at group {g}");
            brute_slot += 1;
        } else {
            assert_eq!(got, None, "inactive group {g} returned Some");
        }
    }
    assert_eq!(brute_slot, expected_active_total);

    // Fit stage 2 with 2-bit symmetric residual on a different sparse mask, then verify full vs tiled merge.
    let merged_s1 = residual_merge_prefix(
        &base_large_recon,
        base_large_digest,
        std::slice::from_ref(&s1_large),
        0,
        total_groups,
        &cancel,
    )
    .unwrap();
    let mask2: Vec<bool> = (0..total_groups)
        .map(|g| g % 11 == 3 || g == 1538)
        .collect();
    let s2_large = residual_fit_stage(
        &master_large,
        &merged_s1,
        s1_large.stage_digest,
        2,
        g_small,
        &mask2,
        2,
        &cancel,
    )
    .unwrap();
    let merged_full = residual_merge_prefix(
        &base_large_recon,
        base_large_digest,
        &[s1_large.clone(), s2_large.clone()],
        0,
        total_groups,
        &cancel,
    )
    .unwrap();
    assert_eq!(merged_full.len(), total_elems);

    // Verify tile crossing 512/1024 boundary and tile ending on the partial tail group.
    for (t_start, t_count) in [(508, 12), (1020, 10), (1535, 4)] {
        let tile = residual_merge_prefix(
            &base_large_recon,
            base_large_digest,
            &[s1_large.clone(), s2_large.clone()],
            t_start,
            t_count,
            &cancel,
        )
        .unwrap();
        let e_start = t_start * g_small;
        let e_end = ((t_start + t_count) * g_small).min(total_elems);
        assert_eq!(tile, merged_full[e_start..e_end]);
    }

    // Verify exact §8.3 96 GiB ledger auxiliary index accounting (4,246,732,800 groups):
    // 530,841,600 B bitmap + 8,294,400 * 4 B rank_512 = 564,019,200 B.
    assert_eq!(
        expected_auxiliary_index_bytes(4_246_732_800).unwrap(),
        530_841_600 + 33_177_600
    );
}

#[test]
fn t_q12_neg() {
    let cancel = CancelToken::new();
    let master_w = [1.0_f32, -3.0, 0.0, 4.0, 2.0, -1.0, 0.5, -0.5];
    let g_size = 4_usize;
    let base = quantize_bin1(&master_w, g_size).unwrap();
    let base_recon = decode_bin1(&base).unwrap();
    let base_digest = base_bin1_digest(&base);

    let s1 = residual_fit_stage(
        &master_w,
        &base_recon,
        base_digest,
        1,
        g_size,
        &[true, true],
        1,
        &cancel,
    )
    .unwrap();
    let r1 = residual_merge_prefix(
        &base_recon,
        base_digest,
        std::slice::from_ref(&s1),
        0,
        2,
        &cancel,
    )
    .unwrap();
    let s2 = residual_fit_stage(
        &master_w,
        &r1,
        s1.stage_digest,
        2,
        g_size,
        &[true, false],
        1,
        &cancel,
    )
    .unwrap();
    let r2 = residual_merge_prefix(
        &base_recon,
        base_digest,
        &[s1.clone(), s2.clone()],
        0,
        2,
        &cancel,
    )
    .unwrap();
    let s3 = residual_fit_stage(
        &master_w,
        &r2,
        s2.stage_digest,
        3,
        g_size,
        &[false, true],
        1,
        &cancel,
    )
    .unwrap();

    // 1. Missing / wrong parent digest on stage 1 -> ResidualChainBroken (exit 56).
    let wrong_base = Digest::hash_domain("wrong_base", b"bad");
    let err = residual_merge_prefix(
        &base_recon,
        wrong_base,
        std::slice::from_ref(&s1),
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 2. Skipped stage 1 ([s2]) -> ResidualChainBroken (exit 56).
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        std::slice::from_ref(&s2),
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 3. Skipped intermediate stage ([s1, s3]) -> ResidualChainBroken (exit 56).
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        &[s1.clone(), s3.clone()],
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 4. Duplicate stage ([s1, s1]) -> ResidualChainBroken (exit 56).
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        &[s1.clone(), s1.clone()],
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 5. Cross-recipe stage 2 (forged stage_index=2 pointing at base_digest instead of s1.stage_digest).
    let rogue_s2 = residual_fit_stage(
        &master_w,
        &r1,
        base_digest,
        2,
        g_size,
        &[true, false],
        1,
        &cancel,
    )
    .unwrap();
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        &[s1.clone(), rogue_s2],
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 6. Corrupted popcnt_rank_512 across multi-chunk (>512 groups) bitmap -> exit 56.
    let mut big_bitmap = vec![0xAA_u8; 130]; // 1,040 bits -> 1,037 groups (3 unused top bits)
    big_bitmap[129] &= 0x1F; // clean top 3 unused bits
    let mut big_rank = build_popcnt_rank_512(&big_bitmap, 1_037).unwrap();
    assert_eq!(big_rank.len(), 3);
    big_rank[1] += 1; // corrupt rank checkpoint
    let err = lookup_sparse_group_slot(&big_bitmap, &big_rank, 1_037, 513).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // Also test corrupted popcnt_rank_512 inside residual_merge_prefix -> exit 56.
    let mut bad_rank_stage = s1.clone();
    bad_rank_stage.popcnt_rank_512[0] = 1;
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        std::slice::from_ref(&bad_rank_stage),
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 7. Dirty trailing padding bits in group_bitmap -> exit 56.
    let mut dirty_bitmap = big_bitmap.clone();
    dirty_bitmap[129] |= 0x80; // set unused padding bit 1039
    let err = build_popcnt_rank_512(&dirty_bitmap, 1_037).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 8. Tampered active_group_codes without matching stage_digest -> exit 56.
    let mut tampered = s1.clone();
    tampered.active_group_codes[0] ^= 0x01;
    let err = residual_merge_prefix(
        &base_recon,
        base_digest,
        std::slice::from_ref(&tampered),
        0,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 9. stage_index == 0 rejected with exit 56.
    let err = residual_fit_stage(
        &master_w,
        &base_recon,
        base_digest,
        0,
        g_size,
        &[true, true],
        1,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ResidualChainBroken));
    assert_eq!(err.cli_exit_code(), 56);

    // 10. Non-finite input and cooperative cancellation.
    let mut nan_w = master_w;
    nan_w[0] = f32::NAN;
    let err = residual_fit_stage(
        &nan_w,
        &base_recon,
        base_digest,
        1,
        g_size,
        &[true, true],
        1,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
    assert_eq!(err.cli_exit_code(), 53);

    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert!(matches!(
        residual_fit_stage(
            &master_w,
            &base_recon,
            base_digest,
            1,
            g_size,
            &[true, true],
            1,
            &cancelled,
        )
        .unwrap_err(),
        CoreError::Cancelled(_)
    ));
}
