//! Unit and integration tests for `tensvode-quant-pack` (`Q18`, `Q26`, `Q47`, `Q71`, `Q74`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod cache_migrate;
mod engram_delta;

use crate::*;
use ed25519_dalek::SigningKey;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    pub(super) fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tvqpack-test-{prefix}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn test_signing_key(seed_byte: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed_byte; 32])
}

pub(super) fn default_caps() -> BTreeSet<String> {
    let mut caps = BTreeSet::new();
    caps.insert(ENGRAM_PAGES_CAPABILITY.to_owned());
    caps.insert("tv.ds41.text.v1".to_owned());
    caps
}

#[test]
fn t_q18_pos() {
    let tmp = TempTestDir::new("q18_pos");
    let pkg_dir = tmp.path().join("pkg_v1");

    let signing_key = test_signing_key(0x42);
    let pub_bytes = signing_key.verifying_key().to_bytes();
    let mut pubkeys = BTreeMap::new();
    pubkeys.insert("release-key-1".to_owned(), pub_bytes);

    let graph_ref = Digest::hash_domain("graph", b"q18-graph");
    let binding_id = Digest::hash_domain("binding", b"q18-binding");
    let var_a = Digest::hash_domain("var", b"a");
    let var_b = Digest::hash_domain("var", b"b");

    // Independent Python-3 cross-verified 4 MiB leaf domain hash golden vector.
    assert_eq!(
        merkle_4m_leaf_hash(0, 0, b"hello-tvqpack").to_hex(),
        "7ee81219454f72860d8038ff0f6fe2342f3d3650b9e832dac1ff3686ac4b4eb2"
    );

    // Multi-leaf (> 4 MiB) payload to exercise cross-leaf streaming Merkle verification & caching.
    let big_len = MERKLE_LEAF_4M_BYTES + 128 * 1024 + 37;
    let big_payload: Vec<u8> = (0..big_len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    let small_4k_payload: Vec<u8> = (0..5000).map(|i| ((i * 13 + 3) & 0xff) as u8).collect();
    let small_16k_payload: Vec<u8> = (0..900).map(|i| ((i * 17 + 1) & 0xff) as u8).collect();

    let key_big = SegmentKey::new("blk.0.ffn.w1", var_a, SegmentRole::Codes, 0, 0);
    let key_scales = SegmentKey::new("blk.0.ffn.w1", var_a, SegmentRole::Scales, 0, 0);
    let key_4k = SegmentKey::new("blk.1.expert.0.up", var_b, SegmentRole::SwarBitplanes, 0, 0);
    let key_16k = SegmentKey::new("blk.2.attn.q", var_b, SegmentRole::RowScales, 1, 2);

    let mut builder =
        PackageBuilder::new("deepseek-v41-flash-1214", "rev-001", graph_ref, binding_id);
    builder
        .with_capability("tv.ds41.text.v1")
        .with_excluded_branch("vision")
        .with_signing_key("release-key-1", signing_key)
        .add_segment(
            key_big.clone(),
            AlignmentTier::Regular64,
            big_payload.clone(),
        )
        .add_segment(
            key_scales.clone(),
            AlignmentTier::Regular64,
            vec![0xab; 120],
        )
        .add_segment(
            key_4k.clone(),
            AlignmentTier::DirectIo4K,
            small_4k_payload.clone(),
        )
        .add_segment(
            key_16k.clone(),
            AlignmentTier::MetalBytesNoCopy16K,
            small_16k_payload.clone(),
        );

    let sealed = builder.seal(&pkg_dir, None).unwrap();
    assert_eq!(sealed.segment_count, 4);
    assert_eq!(sealed.manifest.shards.len(), 3);

    // Open & verify signed package via package.verify.v1.
    let mut handle =
        VerifiedPackageHandle::open_and_verify(&pkg_dir, &default_caps(), &pubkeys, true).unwrap();
    assert_eq!(handle.root_digest(), sealed.root_digest);
    handle.verify_all_shards_full(None).unwrap();

    // Stream-verify across 4 MiB leaf boundary (`package.stream_verify.v1`).
    let got_big = handle.read_verified_segment(&key_big, None).unwrap();
    assert_eq!(got_big, big_payload);
    let got_scales = handle.read_verified_segment(&key_scales, None).unwrap();
    assert_eq!(got_scales, vec![0xab; 120]);
    let got_4k = handle.read_verified_segment(&key_4k, None).unwrap();
    assert_eq!(got_4k, small_4k_payload);
    let got_16k = handle.read_verified_segment(&key_16k, None).unwrap();
    assert_eq!(got_16k, small_16k_payload);

    // Verify multi-level bounded B-Tree (depth 3 with small page cap) and exact lookup.
    let mut many_recs = Vec::new();
    for i in 0..80_u32 {
        many_recs.push(SegmentRecord {
            param_key_id: format!("layer.{i:03}.weight"),
            variant_id: var_a,
            role: SegmentRole::Codes,
            stage: 0,
            part: i,
            shard_id: 0,
            offset_bytes: u64::from(i) * 64,
            payload_bytes: 48,
            aligned_bytes: 64,
            content_sha256: Digest::hash_raw(&i.to_le_bytes()),
        });
    }
    let tree = QidxTree::build_with_page_limit(many_recs.clone(), 512).unwrap();
    assert!(tree.depth() >= 2 && tree.depth() <= MAX_QIDX_DEPTH);
    let verified_tree =
        QidxTree::from_bytes_verified(tree.as_bytes(), tree.root_sha256(), None).unwrap();
    for rec in &many_recs {
        let found = verified_tree
            .lookup_parts(
                &rec.param_key_id,
                rec.variant_id,
                rec.role,
                rec.stage,
                rec.part,
            )
            .unwrap();
        assert_eq!(found.as_ref(), Some(rec));
    }
    assert!(
        verified_tree
            .lookup_parts("layer.999.weight", var_a, SegmentRole::Codes, 0, 0)
            .unwrap()
            .is_none()
    );
}

#[test]
fn t_q18_neg() {
    let tmp = TempTestDir::new("q18_neg");
    let caps = default_caps();
    let empty_keys = BTreeMap::new();

    // 1. Oversized manifest (> 1 MiB) rejected.
    let oversized = vec![b' '; MAX_ROOT_MANIFEST_BYTES + 1];
    assert_eq!(
        validate_manifest(&oversized, &caps, &empty_keys)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    // 2. Duplicate JSON key, float, negative int, and > 2^53-1 int rejected.
    let dup_json = br#"{"magic":"TVQPACK","magic":"TVQPACK","major":1}"#;
    assert_eq!(
        validate_manifest(dup_json, &caps, &empty_keys)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let float_json = br#"{"magic":"TVQPACK","major":1,"minor":0.5}"#;
    assert_eq!(
        validate_manifest(float_json, &caps, &empty_keys)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let neg_json = br#"{"magic":"TVQPACK","major":1,"minor":-1}"#;
    assert_eq!(
        validate_manifest(neg_json, &caps, &empty_keys)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let big_int_json = br#"{"magic":"TVQPACK","major":1,"minor":9007199254740992}"#;
    assert_eq!(
        validate_manifest(big_int_json, &caps, &empty_keys)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    // 3. Unknown major version and unsupported required capability -> UnknownFormat (exit 50).
    let v2_json = br#"{"magic":"TVQPACK","major":2,"future_field":1}"#;
    let err_v2 = validate_manifest(v2_json, &caps, &empty_keys).unwrap_err();
    assert_eq!(err_v2.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(err_v2.cli_exit_code(), 50);

    let bad_cap_json = br#"{"magic":"TVQPACK","major":1,"required_capabilities":["tv.future.v9"]}"#;
    let err_cap = validate_manifest(bad_cap_json, &caps, &empty_keys).unwrap_err();
    assert_eq!(err_cap.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(err_cap.cli_exit_code(), 50);

    // 4. Path escaping rejected -> ClosureIncomplete (exit 58).
    for bad in [
        "../escape.tvq",
        "/etc/passwd",
        "weights\\evil.tvq",
        "C:/win.tvq",
        "a//b",
        ".",
    ] {
        let err = validate_safe_rel_path(bad).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
        assert_eq!(err.cli_exit_code(), 58);
    }

    // 5. Qidx rejects unsorted keys, illegal overlapping spans, depth > 4, tampered page, and cycles.
    let v = Digest::hash_domain("v", b"1");
    let r_b = SegmentRecord {
        param_key_id: "b".to_owned(),
        variant_id: v,
        role: SegmentRole::Codes,
        stage: 0,
        part: 0,
        shard_id: 0,
        offset_bytes: 0,
        payload_bytes: 32,
        aligned_bytes: 64,
        content_sha256: Digest::hash_raw(b"b"),
    };
    let r_a = SegmentRecord {
        param_key_id: "a".to_owned(),
        offset_bytes: 64,
        content_sha256: Digest::hash_raw(b"a"),
        ..r_b.clone()
    };
    assert_eq!(
        QidxTree::build(vec![r_b.clone(), r_a.clone()])
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let r_overlap = SegmentRecord {
        param_key_id: "c".to_owned(),
        offset_bytes: 32,
        aligned_bytes: 64,
        content_sha256: Digest::hash_raw(b"c"),
        ..r_b.clone()
    };
    assert_eq!(
        QidxTree::build(vec![r_b.clone(), r_overlap])
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    // Identical span with different content_sha256 is also an illegal overlap.
    let r_mismatch_same = SegmentRecord {
        param_key_id: "c".to_owned(),
        offset_bytes: 0,
        aligned_bytes: 64,
        content_sha256: Digest::hash_raw(b"different"),
        ..r_b.clone()
    };
    assert_eq!(
        QidxTree::build(vec![r_b.clone(), r_mismatch_same])
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    // Depth > 4 rejected with BlockGeometry (52) using a small page cap.
    let too_many_recs: Vec<SegmentRecord> = (0..120_u32)
        .map(|i| SegmentRecord {
            param_key_id: format!("k.{i:04}"),
            variant_id: v,
            role: SegmentRole::Codes,
            stage: 0,
            part: i,
            shard_id: 0,
            offset_bytes: u64::from(i) * 64,
            payload_bytes: 32,
            aligned_bytes: 64,
            content_sha256: Digest::hash_raw(&i.to_le_bytes()),
        })
        .collect();
    assert_eq!(
        QidxTree::build_with_page_limit(too_many_recs, 260)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    // Cycle / duplicate page reference injected in an internal node rejected with BlockGeometry (52).
    let cycle_recs: Vec<SegmentRecord> = (0..10_u32)
        .map(|i| SegmentRecord {
            param_key_id: format!("c.{i:02}"),
            variant_id: v,
            role: SegmentRole::Codes,
            stage: 0,
            part: i,
            shard_id: 0,
            offset_bytes: u64::from(i) * 64,
            payload_bytes: 32,
            aligned_bytes: 64,
            content_sha256: Digest::hash_raw(&i.to_le_bytes()),
        })
        .collect();
    let multi = QidxTree::build_with_page_limit(cycle_recs, 300).unwrap();
    assert!(multi.depth() >= 2);
    let mut cycle_raw = multi.as_bytes().to_vec();
    let root_off = u64::from_le_bytes(cycle_raw[24..32].try_into().unwrap()) as usize;
    let root_len = u32::from_le_bytes(cycle_raw[32..36].try_into().unwrap()) as usize;
    // Clone first child's (offset, len, sha256) onto second child to trigger visited_offsets cycle check.
    let root_page = &mut cycle_raw[root_off..root_off + root_len];
    let child_count = u32::from_le_bytes(root_page[2..6].try_into().unwrap()) as usize;
    assert!(child_count >= 2);
    let entry_span = (root_len - 6) / child_count;
    let first_meta = root_page[6 + entry_span - 44..6 + entry_span].to_vec();
    root_page[6 + 2 * entry_span - 44..6 + 2 * entry_span].copy_from_slice(&first_meta);
    let forged_root = Digest::hash_raw(&cycle_raw[root_off..root_off + root_len]);
    cycle_raw[40..72].copy_from_slice(forged_root.as_bytes());
    assert_eq!(
        QidxTree::from_bytes_verified(&cycle_raw, forged_root, None)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let valid_qidx = QidxTree::build(vec![r_a, r_b]).unwrap();
    let mut tampered_qidx = valid_qidx.as_bytes().to_vec();
    let last = tampered_qidx.len() - 1;
    tampered_qidx[last] ^= 0x01;
    assert_eq!(
        QidxTree::from_bytes_verified(&tampered_qidx, valid_qidx.root_sha256(), None)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );

    // 6. Signed package tamper, bad signature, atomic overwrite refusal (exit 64), and symlink rejection (exit 58).
    let pkg_dir = tmp.path().join("sealed_pkg");
    let signing_key = test_signing_key(0x77);
    let mut pubkeys = BTreeMap::new();
    pubkeys.insert("k1".to_owned(), signing_key.verifying_key().to_bytes());
    let key = SegmentKey::new("w.0", v, SegmentRole::Codes, 0, 0);
    let mut b = PackageBuilder::new(
        "llama",
        "r1",
        Digest::hash_raw(b"g"),
        Digest::hash_raw(b"b"),
    );
    b.with_signing_key("k1", signing_key).add_segment(
        key.clone(),
        AlignmentTier::Regular64,
        vec![0x5a; 100],
    );
    b.seal(&pkg_dir, None).unwrap();

    // Refuses overwrite of existing destination -> SnapshotLeaseConflict (exit 64).
    let mut b2 = PackageBuilder::new(
        "llama",
        "r1",
        Digest::hash_raw(b"g"),
        Digest::hash_raw(b"b"),
    );
    b2.add_segment(key.clone(), AlignmentTier::Regular64, vec![0x5a; 100]);
    let ov_err = b2.seal(&pkg_dir, None).unwrap_err();
    assert_eq!(
        ov_err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(ov_err.cli_exit_code(), 64);

    // Wrong signing public key -> MerkleVerifyFailed (exit 62).
    let mut wrong_keys = BTreeMap::new();
    wrong_keys.insert(
        "k1".to_owned(),
        test_signing_key(0x99).verifying_key().to_bytes(),
    );
    let sig_err =
        VerifiedPackageHandle::open_and_verify(&pkg_dir, &caps, &wrong_keys, true).unwrap_err();
    assert_eq!(
        sig_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(sig_err.cli_exit_code(), 62);

    // Flip 1 byte in shard -> stream_verify rejects with MerkleVerifyFailed (exit 62).
    let mut handle =
        VerifiedPackageHandle::open_and_verify(&pkg_dir, &caps, &pubkeys, true).unwrap();
    let shard_rel = handle.manifest().shards[0].relative_path.clone();
    let shard_abs = pkg_dir.join(&shard_rel);
    let mut raw_shard = fs::read(&shard_abs).unwrap();
    raw_shard[0] ^= 0xff;
    fs::write(&shard_abs, &raw_shard).unwrap();
    let read_err = handle.read_verified_segment(&key, None).unwrap_err();
    assert_eq!(
        read_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(read_err.cli_exit_code(), 62);

    // Cancelled seal cleans up staging directory with zero leftovers.
    let cancel_dir = tmp.path().join("cancelled_pkg");
    let tok = CancelToken::new();
    tok.cancel();
    let mut bc = PackageBuilder::new(
        "llama",
        "r1",
        Digest::hash_raw(b"g"),
        Digest::hash_raw(b"b"),
    );
    bc.add_segment(key, AlignmentTier::Regular64, vec![1; 64]);
    assert!(matches!(
        bc.seal(&cancel_dir, Some(&tok)),
        Err(CoreError::Cancelled(_))
    ));
    assert!(!cancel_dir.exists());

    // Symlink escape inside package directory -> ClosureIncomplete (exit 58).
    #[cfg(unix)]
    {
        let sym_pkg = tmp.path().join("sym_pkg");
        fs::create_dir_all(&sym_pkg).unwrap();
        let outside = tmp.path().join("outside.txt");
        fs::write(&outside, b"secret").unwrap();
        std::os::unix::fs::symlink(&outside, sym_pkg.join(MANIFEST_REL_PATH)).unwrap();
        let sym_err =
            VerifiedPackageHandle::open_and_verify(&sym_pkg, &caps, &pubkeys, false).unwrap_err();
        assert_eq!(
            sym_err.quant_code(),
            Some(QuantErrorCode::ClosureIncomplete)
        );
    }

    // Stream verify rejects short-read shard with IoAlignmentOrShortRead (63).
    let data = vec![0x33_u8; 4096];
    let tree = build_4m_merkle_tree_from_bytes(0, &data).unwrap();
    let mut truncated = Cursor::new(&data[..1024]);
    let sr_err = stream_verify_slice_4m(
        &mut truncated,
        0,
        data.len() as u64,
        tree.root(),
        &tree,
        0,
        512,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(
        sr_err.quant_code(),
        Some(QuantErrorCode::IoAlignmentOrShortRead)
    );
}

#[test]
fn t_q26_pos() {
    cache_migrate::run_q26_pos();
}

#[test]
fn t_q26_neg() {
    cache_migrate::run_q26_neg();
}

#[test]
fn t_q47_pos() {
    cache_migrate::run_q47_pos();
}

#[test]
fn t_q47_neg() {
    cache_migrate::run_q47_neg();
}

#[test]
fn t_q71_pos() {
    engram_delta::run_q71_pos();
}

#[test]
fn t_q71_neg() {
    engram_delta::run_q71_neg();
}

#[test]
fn t_q74_pos() {
    engram_delta::run_q74_pos();
}

#[test]
fn t_q74_neg() {
    engram_delta::run_q74_neg();
}
