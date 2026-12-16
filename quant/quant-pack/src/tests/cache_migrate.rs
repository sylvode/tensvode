//! Device repack cache (`Q26`) and read-only legacy artifact migration (`Q47`) tests.

use super::{TempTestDir, default_caps};
use crate::*;
use std::collections::BTreeMap;
use std::fs;
use tensvode_quant_codec::{
    LegacyProvenanceProof, RepackKind, encode_q4_0_standard, encode_q6_k_standard, layout_repack,
    repack_q6k_interleaved_to_linear,
};

fn build_legacy_q40_bytes(scale_f32: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&scale_f32.to_le_bytes());
    for j in 0..16_u8 {
        let lo = (j + 3) & 0x0f;
        let hi = (15 - j) & 0x0f;
        out.push(lo | (hi << 4));
    }
    out
}

pub(super) fn run_q26_pos() {
    let tmp = TempTestDir::new("q26_pos");
    let pkg_dir = tmp.path().join("immutable_src_pkg");
    let cache_dir = tmp.path().join("external_repack_cache");

    let q40_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let canonical_q40 = encode_q4_0_standard(&q40_vals).unwrap();
    let q6k_vals: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.05).collect();
    let canonical_q6k = encode_q6_k_standard(&q6k_vals).unwrap();

    let v = Digest::hash_domain("var", b"q26");
    let k_q40 = SegmentKey::new("blk.0.q40", v, SegmentRole::Codes, 0, 0);
    let k_q6k = SegmentKey::new("blk.0.q6k", v, SegmentRole::Codes, 0, 0);

    let mut b = PackageBuilder::new("qwen", "r1", Digest::hash_raw(b"g"), Digest::hash_raw(b"b"));
    b.add_segment(
        k_q40.clone(),
        AlignmentTier::DirectIo4K,
        canonical_q40.clone(),
    )
    .add_segment(
        k_q6k.clone(),
        AlignmentTier::MetalBytesNoCopy16K,
        canonical_q6k.clone(),
    );
    let sealed = b.seal(&pkg_dir, None).unwrap();

    // Snapshot SHA-256 of every file inside the immutable source package.
    let manifest_sha_before = Digest::hash_raw(&fs::read(pkg_dir.join(MANIFEST_REL_PATH)).unwrap());
    let shard0_sha_before = Digest::hash_raw(
        &fs::read(pkg_dir.join(&sealed.manifest.shards[0].relative_path)).unwrap(),
    );

    let cache = DeviceRepackCache::new(cache_dir).unwrap();
    cache.ensure_outside_package(&pkg_dir).unwrap();

    let metal_key = PackCacheKey {
        package_root_digest: sealed.root_digest,
        chip_fingerprint: "apple-m5-max-metal4".to_owned(),
        driver_version: "macos-16.0".to_owned(),
        alignment_bytes: AlignmentTier::MetalBytesNoCopy16K.as_u64(),
    };
    let linux_key = PackCacheKey {
        package_root_digest: sealed.root_digest,
        chip_fingerprint: "nvidia-sm80-a100".to_owned(),
        driver_version: "cuda-12.6".to_owned(),
        alignment_bytes: AlignmentTier::DirectIo4K.as_u64(),
    };

    let meta_q6k = cache
        .put_repacked_slab(
            &metal_key,
            "blk.0.q6k",
            RepackKind::Q6kInterleavedToLinear,
            &canonical_q6k,
        )
        .unwrap();
    assert_eq!(meta_q6k.aligned_slab_len, 16384);

    let meta_q40 = cache
        .put_repacked_slab(
            &linux_key,
            "blk.0.q40",
            RepackKind::Q40SplitHalfToAdjacent,
            &canonical_q40,
        )
        .unwrap();
    assert_eq!(meta_q40.aligned_slab_len, 4096);

    // Retrieve & prove lossless inverse restores exact canonical bytes bit-for-bit.
    let hit_q6k = cache
        .get_repacked_slab(&metal_key, "blk.0.q6k", Digest::hash_raw(&canonical_q6k))
        .unwrap()
        .unwrap();
    assert_eq!(hit_q6k.aligned_bytes.len(), 16384);
    let restored_q6k =
        layout_repack(RepackKind::Q6kLinearToInterleaved, hit_q6k.payload()).unwrap();
    assert_eq!(restored_q6k, canonical_q6k);

    let hit_q40 = cache
        .get_repacked_slab(&linux_key, "blk.0.q40", Digest::hash_raw(&canonical_q40))
        .unwrap()
        .unwrap();
    assert_eq!(hit_q40.aligned_bytes.len(), 4096);
    let restored_q40 =
        layout_repack(RepackKind::Q40AdjacentToSplitHalf, hit_q40.payload()).unwrap();
    assert_eq!(restored_q40, canonical_q40);

    // Discard derived cache and prove source package SHA-256 is 100% untouched.
    cache.discard_all().unwrap();
    assert_eq!(
        Digest::hash_raw(&fs::read(pkg_dir.join(MANIFEST_REL_PATH)).unwrap()),
        manifest_sha_before
    );
    assert_eq!(
        Digest::hash_raw(
            &fs::read(pkg_dir.join(&sealed.manifest.shards[0].relative_path)).unwrap()
        ),
        shard0_sha_before
    );
}

pub(super) fn run_q26_neg() {
    let tmp = TempTestDir::new("q26_neg");
    let pkg_dir = tmp.path().join("src_pkg");
    fs::create_dir_all(&pkg_dir).unwrap();

    // 1. Placing repack cache inside source package -> ClosureIncomplete (58).
    let bad_cache = DeviceRepackCache::new(pkg_dir.join("derived_cache")).unwrap();
    assert_eq!(
        bad_cache
            .ensure_outside_package(&pkg_dir)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );

    // 2. Cross-chip & cross-driver mismatch -> clean cache miss (Ok(None)).
    let cache = DeviceRepackCache::new(tmp.path().join("ok_cache")).unwrap();
    let root = Digest::hash_raw(b"pkg-root");
    let m5_key = PackCacheKey {
        package_root_digest: root,
        chip_fingerprint: "apple-m5-max".to_owned(),
        driver_version: "macos-16.0".to_owned(),
        alignment_bytes: 16384,
    };
    let m2_key = PackCacheKey {
        chip_fingerprint: "apple-m2-max".to_owned(),
        ..m5_key.clone()
    };
    let q40_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
    let canonical = encode_q4_0_standard(&q40_vals).unwrap();
    cache
        .put_repacked_slab(
            &m5_key,
            "seg.0",
            RepackKind::Q40SplitHalfToAdjacent,
            &canonical,
        )
        .unwrap();
    assert!(
        cache
            .get_repacked_slab(&m2_key, "seg.0", Digest::hash_raw(&canonical))
            .unwrap()
            .is_none()
    );

    // 3. Lossy transform masquerading as layout repack -> LossyNotAuthorized (exit 59).
    let lossy_err = cache
        .put_custom_repacked_slab(
            &m5_key,
            "seg.lossy",
            "fake_lossy_repack",
            &canonical,
            &canonical,
            |buf| {
                let mut mutated = buf.to_vec();
                mutated[0] ^= 0x01;
                Ok(mutated)
            },
        )
        .unwrap_err();
    assert_eq!(
        lossy_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(lossy_err.cli_exit_code(), 59);

    // 4. Invalid alignment -> IoAlignmentOrShortRead (63).
    let bad_align = PackCacheKey {
        alignment_bytes: 100,
        ..m5_key.clone()
    };
    assert_eq!(
        bad_align.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::IoAlignmentOrShortRead)
    );

    // 5. Tampered cached slab on disk -> MerkleVerifyFailed (62).
    let key_dir = cache.root().join(m5_key.digest().to_hex());
    for entry in fs::read_dir(&key_dir).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|e| e.to_str()) == Some("slab") {
            let mut bytes = fs::read(&p).unwrap();
            bytes[0] ^= 0xff;
            fs::write(&p, &bytes).unwrap();
        }
    }
    let tamper_err = cache
        .get_repacked_slab(&m5_key, "seg.0", Digest::hash_raw(&canonical))
        .unwrap_err();
    assert_eq!(
        tamper_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(tamper_err.cli_exit_code(), 62);
}

pub(super) fn run_q47_pos() {
    let tmp = TempTestDir::new("q47_pos");
    let proof = LegacyProvenanceProof {
        generator_tag: "tensvode-legacy-v0.1.0".to_owned(),
        manifest_sha256: Digest::hash_raw(b"legacy-manifest-v0"),
    };

    // 1. Lossless Q40 migration (FP32 scale 0.25 roundtrips bit-identically in FP16).
    let src_lossless = tmp.path().join("legacy_q40_exact.bin");
    let raw_exact = build_legacy_q40_bytes(0.25);
    fs::write(&src_lossless, &raw_exact).unwrap();
    let sha_before = Digest::hash_raw(&raw_exact);

    let rb_exact = verify_legacy_rollback_target(
        &raw_exact,
        "rollback-legacy-exact-v0",
        LegacyFormatKind::TvLegacyQ40F32sV0,
        32,
        Some(&proof),
    )
    .unwrap();

    let out_exact = tmp.path().join("migrated_exact_pkg");
    let (sum_exact, entry_exact) = migrate_legacy_file_to_package(
        &MigrateRequest {
            source_path: src_lossless.clone(),
            source_id: "legacy-q40-exact".to_owned(),
            format: LegacyFormatKind::TvLegacyQ40F32sV0,
            num_elements: 32,
            provenance: Some(proof.clone()),
            allow_lossy_export: false,
            model_family: "llama".to_owned(),
            source_model_rev: "legacy-v0".to_owned(),
            param_key_id: "blk.0.attn_q".to_owned(),
            rollback_target: rb_exact,
        },
        &out_exact,
        None,
        None,
    )
    .unwrap();
    assert_eq!(entry_exact.action, MigrateAction::LosslessRepack);
    assert_eq!(entry_exact.first_diff_idx, None);
    assert_eq!(entry_exact.max_abs_err, 0.0);
    assert_eq!(entry_exact.source_sha256, sha_before);
    assert_eq!(
        Digest::hash_raw(&fs::read(&src_lossless).unwrap()),
        sha_before
    );

    // Output package cold-opens and verifies, and can itself serve as a verified package rollback target.
    let rb_pkg = verify_package_rollback_target(
        &out_exact,
        "rollback-tvqpack-v1",
        &default_caps(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(rb_pkg.artifact_sha256, sum_exact.root_digest);

    // 2. Authorized lossy FP32 -> FP16 scale narrowing (`0.33333334_f32`).
    let src_lossy = tmp.path().join("legacy_q40_lossy.bin");
    let raw_lossy = build_legacy_q40_bytes(1.0_f32 / 3.0_f32);
    fs::write(&src_lossy, &raw_lossy).unwrap();
    let (_sum_lossy, entry_lossy) = migrate_legacy_file_to_package(
        &MigrateRequest {
            source_path: src_lossy.clone(),
            source_id: "legacy-q40-lossy".to_owned(),
            format: LegacyFormatKind::TvLegacyQ40F32sV0,
            num_elements: 32,
            provenance: Some(proof.clone()),
            allow_lossy_export: true,
            model_family: "llama".to_owned(),
            source_model_rev: "legacy-v0".to_owned(),
            param_key_id: "blk.1.attn_q".to_owned(),
            rollback_target: rb_pkg.clone(),
        },
        &tmp.path().join("migrated_lossy_pkg"),
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        entry_lossy.action,
        MigrateAction::AuthorizedLossyScaleNarrowing
    );
    assert!(entry_lossy.first_diff_idx.is_some());
    assert!(entry_lossy.max_abs_err > 0.0);
    assert_eq!(
        Digest::hash_raw(&fs::read(&src_lossy).unwrap()),
        Digest::hash_raw(&raw_lossy)
    );

    // 3. Lossless Q6_K linear -> interleaved migration + persistent `migrate_ledger.json`.
    let q6k_vals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.02).collect();
    let q6k_interleaved = encode_q6_k_standard(&q6k_vals).unwrap();
    let q6k_linear = repack_q6k_interleaved_to_linear(&q6k_interleaved).unwrap();
    let src_q6k = tmp.path().join("legacy_q6k_linear.bin");
    fs::write(&src_q6k, &q6k_linear).unwrap();
    let (_sum_q6k, entry_q6k) = migrate_legacy_file_to_package(
        &MigrateRequest {
            source_path: src_q6k,
            source_id: "legacy-q6k-linear".to_owned(),
            format: LegacyFormatKind::TvLegacyQ6kLinearV0,
            num_elements: 256,
            provenance: Some(proof),
            allow_lossy_export: false,
            model_family: "llama".to_owned(),
            source_model_rev: "legacy-v0".to_owned(),
            param_key_id: "blk.2.ffn_down".to_owned(),
            rollback_target: rb_pkg,
        },
        &tmp.path().join("migrated_q6k_pkg"),
        None,
        None,
    )
    .unwrap();
    assert_eq!(entry_q6k.action, MigrateAction::LosslessRepack);
    assert_eq!(entry_q6k.first_diff_idx, None);
    assert_eq!(entry_q6k.max_abs_err, 0.0);

    let ledger_path = tmp.path().join("migrate_ledger.json");
    let mut ledger = MigrateLedger::new();
    ledger.push_verified(entry_exact).unwrap();
    ledger.push_verified(entry_lossy).unwrap();
    ledger.push_verified(entry_q6k).unwrap();
    ledger.write_json(&ledger_path).unwrap();
    let reloaded = MigrateLedger::read_and_validate(&ledger_path).unwrap();
    assert_eq!(reloaded.entries.len(), 3);
}

pub(super) fn run_q47_neg() {
    let tmp = TempTestDir::new("q47_neg");
    let proof = LegacyProvenanceProof {
        generator_tag: "tensvode-legacy-v0.1.0".to_owned(),
        manifest_sha256: Digest::hash_raw(b"legacy-manifest"),
    };

    let raw_lossy = build_legacy_q40_bytes(1.0_f32 / 3.0_f32);
    let src_path = tmp.path().join("lossy.bin");
    fs::write(&src_path, &raw_lossy).unwrap();

    let valid_rb = verify_legacy_rollback_target(
        &raw_lossy,
        "valid-rb",
        LegacyFormatKind::TvLegacyQ40F32sV0,
        32,
        Some(&proof),
    )
    .unwrap();

    // 1. Unproven legacy blob -> AmbiguousLegacy (exit 51).
    let no_proof_err = migrate_legacy_file_to_package(
        &MigrateRequest {
            source_path: src_path.clone(),
            source_id: "unproven-blob".to_owned(),
            format: LegacyFormatKind::TvLegacyQ40F32sV0,
            num_elements: 32,
            provenance: None,
            allow_lossy_export: true,
            model_family: "llama".to_owned(),
            source_model_rev: "legacy".to_owned(),
            param_key_id: "blk.0.w".to_owned(),
            rollback_target: valid_rb.clone(),
        },
        &tmp.path().join("out_unproven"),
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(
        no_proof_err.quant_code(),
        Some(QuantErrorCode::AmbiguousLegacy)
    );
    assert_eq!(no_proof_err.cli_exit_code(), 51);

    // 2. Lossy FP32->FP16 narrowing without allow_lossy_export -> LossyNotAuthorized (exit 59).
    let lossy_err = migrate_legacy_file_to_package(
        &MigrateRequest {
            source_path: src_path,
            source_id: "lossy-denied".to_owned(),
            format: LegacyFormatKind::TvLegacyQ40F32sV0,
            num_elements: 32,
            provenance: Some(proof.clone()),
            allow_lossy_export: false,
            model_family: "llama".to_owned(),
            source_model_rev: "legacy".to_owned(),
            param_key_id: "blk.0.w".to_owned(),
            rollback_target: valid_rb,
        },
        &tmp.path().join("out_lossy_denied"),
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(
        lossy_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(lossy_err.cli_exit_code(), 59);

    // 3. Corrupted legacy Q40/Q80 refused as rollback target (truncated & NaN scale).
    let corrupt_truncated = &raw_lossy[..17];
    assert_eq!(
        verify_legacy_rollback_target(
            corrupt_truncated,
            "bad-rb-len",
            LegacyFormatKind::TvLegacyQ40F32sV0,
            32,
            Some(&proof),
        )
        .unwrap_err()
        .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let corrupt_nan = build_legacy_q40_bytes(f32::NAN);
    assert_eq!(
        verify_legacy_rollback_target(
            &corrupt_nan,
            "bad-rb-nan",
            LegacyFormatKind::TvLegacyQ40F32sV0,
            32,
            Some(&proof),
        )
        .unwrap_err()
        .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    // 4. Unverified RollbackTarget rejected by MigrateLedger.
    let unverified_rb = RollbackTarget {
        target_id: "fake-rb".to_owned(),
        artifact_kind: "legacy.tv_q40_f32s_v0".to_owned(),
        artifact_sha256: Digest::hash_raw(b"x"),
        provenance_digest: Digest::hash_raw(b"y"),
        verified: false,
    };
    assert_eq!(
        unverified_rb.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
}
