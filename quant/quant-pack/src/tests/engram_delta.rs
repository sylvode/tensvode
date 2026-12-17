//! Engram dual-tree small-page (`Q71`, DS.5, DS.10) and Delta/Standalone materialization (`Q74`, DS.7) tests.

use super::{TempTestDir, default_caps, test_signing_key};
use crate::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use tensvode_quant_core::QuantDomain;
use tensvode_quant_ir::{Binding, ExpertOrigin, ParamKey, ParamRole, QuantSpec, ResidencyKind};

fn make_engram_inputs(layer_seed: u8, row_count: u64) -> (Vec<u8>, Vec<u8>) {
    let mut weights = vec![0_u8; (row_count * ENGRAM_WEIGHT_ROW_BYTES) as usize];
    let mut scales = vec![0_u8; (row_count * ENGRAM_SCALE_ROW_BYTES) as usize];
    for r in 0..row_count as usize {
        for c in 0..ENGRAM_WEIGHT_ROW_BYTES as usize {
            weights[r * 256 + c] = layer_seed
                .wrapping_add((r as u8).wrapping_mul(7))
                .wrapping_add(c as u8);
        }
        for s in 0..ENGRAM_SCALE_ROW_BYTES as usize {
            scales[r * 8 + s] = 120_u8.wrapping_add(((r + s + usize::from(layer_seed)) % 15) as u8);
        }
    }
    (weights, scales)
}

pub(super) fn run_q71_pos() {
    // 1. Exact DeepSeek-V4.1-Flash-1214 DS.5 / DS.10 integer pagination budget verification.
    let l1_4k = EngramPageGeometry::compute(384_006_168, ENGRAM_PAGE_4K).unwrap();
    let l14_4k = EngramPageGeometry::compute(384_016_682, ENGRAM_PAGE_4K).unwrap();
    assert_eq!(l1_4k.rows_per_page, 15);
    assert_eq!(l1_4k.tail_pad_bytes_full_page, 136);
    assert_eq!(l1_4k.page_count, 25_600_412);
    assert_eq!(l14_4k.page_count, 25_601_113);
    assert_eq!(
        l1_4k.total_shard_bytes + l14_4k.total_shard_bytes,
        209_721_446_400
    );

    let l1_16k = EngramPageGeometry::compute(384_006_168, ENGRAM_PAGE_16K).unwrap();
    let l14_16k = EngramPageGeometry::compute(384_016_682, ENGRAM_PAGE_16K).unwrap();
    assert_eq!(l1_16k.rows_per_page, 62);
    assert_eq!(l1_16k.tail_pad_bytes_full_page, 16);
    assert_eq!(l1_16k.page_count, 6_193_648);
    assert_eq!(l14_16k.page_count, 6_193_818);
    assert_eq!(
        l1_16k.total_shard_bytes + l14_16k.total_shard_bytes,
        202_956_242_944
    );
    assert_eq!(
        l1_16k.leaf_table_bytes + l14_16k.leaf_table_bytes,
        396_398_912
    );

    // 2. Exact DS.10 synthetic test vector #4 (`raw_pages = [b"ABCD", b"EFGH", b"IJ\0\0"]`).
    let ds10_geom = EngramPageGeometry::compute_custom(5, 2, 4).unwrap();
    let ds10_pages: [&[u8]; 3] = [b"ABCD", b"EFGH", b"IJ\x00\x00"];
    let valid_cnt = [2_u64, 2, 1];
    let leaves: Vec<Digest> = (0..3)
        .map(|p| engram_small_page_leaf_hash(1, 14, p as u64, valid_cnt[p], ds10_pages[p]))
        .collect();
    assert_eq!(
        leaves[0].to_hex(),
        "255606ff3ad4cb534f591baa2d1e43a6bf8e10819400f9991b69e4f077226551"
    );
    assert_eq!(
        leaves[1].to_hex(),
        "e716c317f34d8cca8b3dbc24b1147aaa80943ae4caa000dcd611cef2c584514e"
    );
    assert_eq!(
        leaves[2].to_hex(),
        "14747193b0742ec7a1798b939398491afba2e423b55140df562e127dc22ba769"
    );
    let ds10_tree = EngramSmallPageTree::from_leaves(1, 14, ds10_geom, leaves).unwrap();
    assert_eq!(
        ds10_tree.root().to_hex(),
        "073c850760c1b0e5a5ea704d4c1660b0e0bc115f59bfe34a9a7f3230bbdb69aa"
    );
    let ds10_table = ds10_tree.to_leaf_table();
    let mut disk = Vec::new();
    for p in ds10_pages {
        disk.extend_from_slice(p);
    }
    let gather = verify_and_gather_engram_rows_with_geometry(
        &mut Cursor::new(&disk),
        1,
        14,
        ds10_geom,
        &[3, 0, 3, 4],
        EngramPageAnchor::LeafTable(&ds10_table),
    )
    .unwrap();
    assert_eq!(gather.rows, b"GHABGHIJ");
    assert_eq!(gather.unique_pages_read, 3);

    // 3. Full 4 KiB (15 rows/page) + 16 KiB (62 rows/page) dual-cursor interleaved build & package verification.
    let tmp = TempTestDir::new("q71_pos");
    let pkg_dir = tmp.path().join("ds41_engram");
    let (w_l1, s_l1) = make_engram_inputs(1, 47); // 4 pages @ 4 KiB (15, 15, 15, 2)
    let (w_l14, s_l14) = make_engram_inputs(14, 130); // 3 pages @ 16 KiB (62, 62, 6)

    // Verify direct standalone dual-cursor streaming interleaver output matches independent 4 MiB tree.
    let mut streamed_4k = Vec::new();
    let out_4k = build_engram_paged_shard_interleaved(
        &mut Cursor::new(&w_l1),
        &mut Cursor::new(&s_l1),
        47,
        7,
        1,
        ENGRAM_PAGE_4K,
        &mut streamed_4k,
    )
    .unwrap();
    assert_eq!(out_4k.geometry.page_count, 4);
    assert_eq!(streamed_4k.len() as u64, 4 * ENGRAM_PAGE_4K);
    let indep_4m = build_4m_merkle_tree_from_bytes(7, &streamed_4k).unwrap();
    assert_eq!(out_4k.shard_tree_4m.root(), indep_4m.root());

    // Seal both L1 (4 KiB) and L14 (16 KiB) inside a signed TVQPACK and verify via handle.
    let sk = test_signing_key(0x55);
    let mut pubkeys = BTreeMap::new();
    pubkeys.insert("engram-signer".to_owned(), sk.verifying_key().to_bytes());
    let mut builder = PackageBuilder::new(
        "deepseek-v41-flash-1214",
        "rev-ds41",
        Digest::hash_raw(b"ds-graph"),
        Digest::hash_raw(b"ds-bind"),
    );
    builder
        .with_signing_key("engram-signer", sk)
        .add_engram_table(EngramShardInput {
            layer_id: 1,
            row_count: 47,
            page_bytes: ENGRAM_PAGE_4K,
            weight_bytes: w_l1.clone(),
            scale_bytes: s_l1.clone(),
        })
        .add_engram_table(EngramShardInput {
            layer_id: 14,
            row_count: 130,
            page_bytes: ENGRAM_PAGE_16K,
            weight_bytes: w_l14.clone(),
            scale_bytes: s_l14.clone(),
        });
    let sealed = builder.seal(&pkg_dir, None).unwrap();
    assert!(
        sealed
            .manifest
            .required_capabilities
            .iter()
            .any(|c| c == ENGRAM_PAGES_CAPABILITY)
    );

    let handle =
        VerifiedPackageHandle::open_and_verify(&pkg_dir, &default_caps(), &pubkeys, true).unwrap();
    handle.verify_all_shards_full(None).unwrap();

    // Gather duplicate & out-of-order rows from L1 (4 KiB) and L14 (16 KiB).
    let req_l1 = [46_u64, 0, 15, 46, 1, 30]; // pages 3, 0, 1, 3, 0, 2 -> 4 unique pages
    let got_l1 = handle.gather_verified_engram_rows(1, &req_l1).unwrap();
    assert_eq!(got_l1.unique_pages_read, 4);
    for (idx, &row_id) in req_l1.iter().enumerate() {
        let r = row_id as usize;
        let got_row = &got_l1.rows[idx * 264..(idx + 1) * 264];
        assert_eq!(&got_row[..256], &w_l1[r * 256..(r + 1) * 256]);
        assert_eq!(&got_row[256..264], &s_l1[r * 8..(r + 1) * 8]);
    }

    let req_l14 = [129_u64, 62, 129, 0]; // pages 2, 1, 2, 0 -> 3 unique pages
    let got_l14 = handle.gather_verified_engram_rows(14, &req_l14).unwrap();
    assert_eq!(got_l14.unique_pages_read, 3);
    for (idx, &row_id) in req_l14.iter().enumerate() {
        let r = row_id as usize;
        let got_row = &got_l14.rows[idx * 264..(idx + 1) * 264];
        assert_eq!(&got_row[..256], &w_l14[r * 256..(r + 1) * 256]);
        assert_eq!(&got_row[256..264], &s_l14[r * 8..(r + 1) * 8]);
    }

    // Verify per-page proof map anchor works identically.
    let mut proofs = BTreeMap::new();
    for p in 0..out_4k.geometry.page_count {
        proofs.insert(p, out_4k.small_page_tree.proof_for_page(p).unwrap());
    }
    let via_proofs = verify_and_gather_engram_rows(
        &mut Cursor::new(&streamed_4k),
        7,
        1,
        47,
        ENGRAM_PAGE_4K,
        &[15, 0, 15],
        EngramPageAnchor::Proofs {
            small_page_root: out_4k.small_page_tree.root(),
            proofs: &proofs,
        },
    )
    .unwrap();
    assert_eq!(via_proofs.unique_pages_read, 2);
}

pub(super) fn run_q71_neg() {
    // 1. Exact DS.10 tamper vector (`b"ABCD"` -> `b"ABXD"`) -> MerkleVerifyFailed (exit 62).
    let ds10_geom = EngramPageGeometry::compute_custom(5, 2, 4).unwrap();
    let ds10_pages: [&[u8]; 3] = [b"ABCD", b"EFGH", b"IJ\x00\x00"];
    let leaves: Vec<Digest> = [2_u64, 2, 1]
        .iter()
        .enumerate()
        .map(|(p, &v)| engram_small_page_leaf_hash(1, 14, p as u64, v, ds10_pages[p]))
        .collect();
    let table = EngramSmallPageTree::from_leaves(1, 14, ds10_geom, leaves)
        .unwrap()
        .to_leaf_table();
    let tampered_disk = b"ABXDEFGHIJ\x00\x00";
    let err = verify_and_gather_engram_rows_with_geometry(
        &mut Cursor::new(tampered_disk),
        1,
        14,
        ds10_geom,
        &[1],
        EngramPageAnchor::LeafTable(&table),
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::MerkleVerifyFailed));
    assert_eq!(err.cli_exit_code(), 62);

    // 2. Single-byte tamper, non-zero tail pad, cross-layer swap -> MerkleVerifyFailed (62).
    let (w, s) = make_engram_inputs(3, 20);
    let mut shard_buf = Vec::new();
    let built = build_engram_paged_shard_interleaved(
        &mut Cursor::new(&w),
        &mut Cursor::new(&s),
        20,
        2,
        1,
        ENGRAM_PAGE_4K,
        &mut shard_buf,
    )
    .unwrap();

    // Non-zero tail pad (last byte of page 0 is inside 136 B tail pad).
    let mut bad_tail = shard_buf.clone();
    bad_tail[ENGRAM_PAGE_4K as usize - 1] = 0x01;
    // Even if an attacker forged a matching leaf hash over the non-zero tail page, must still fail 62!
    let forged_leaf =
        engram_small_page_leaf_hash(2, 1, 0, 15, &bad_tail[..ENGRAM_PAGE_4K as usize]);
    let mut forged_leaves = built.small_page_tree.leaves().to_vec();
    forged_leaves[0] = forged_leaf;
    let forged_tree =
        EngramSmallPageTree::from_leaves(2, 1, built.geometry, forged_leaves).unwrap();
    let tail_err = verify_and_gather_engram_rows(
        &mut Cursor::new(&bad_tail),
        2,
        1,
        20,
        ENGRAM_PAGE_4K,
        &[0],
        EngramPageAnchor::Tree(&forged_tree),
    )
    .unwrap_err();
    assert_eq!(
        tail_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(tail_err.cli_exit_code(), 62);

    // Cross-layer swap (querying layer 1 shard as layer 14 against layer 1 anchor) -> exit 62!
    let swap_err = verify_and_gather_engram_rows(
        &mut Cursor::new(&shard_buf),
        2,
        14,
        20,
        ENGRAM_PAGE_4K,
        &[0],
        EngramPageAnchor::Tree(&built.small_page_tree),
    )
    .unwrap_err();
    assert_eq!(
        swap_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(swap_err.cli_exit_code(), 62);

    // 3. Reader without `tv.engram.pages.v1` capability attempting to open Engram package -> exit 50!
    let tmp = TempTestDir::new("q71_neg_cap");
    let pkg_dir = tmp.path().join("engram_pkg");
    let mut b = PackageBuilder::new("ds41", "r1", Digest::hash_raw(b"g"), Digest::hash_raw(b"b"));
    b.add_engram_table(EngramShardInput {
        layer_id: 1,
        row_count: 20,
        page_bytes: ENGRAM_PAGE_4K,
        weight_bytes: w,
        scale_bytes: s,
    });
    b.seal(&pkg_dir, None).unwrap();

    let no_engram_caps = BTreeSet::new();
    let cap_err =
        VerifiedPackageHandle::open_and_verify(&pkg_dir, &no_engram_caps, &BTreeMap::new(), false)
            .unwrap_err();
    assert_eq!(cap_err.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(cap_err.cli_exit_code(), 50);
}

pub(super) fn run_q74_pos() {
    let tmp = TempTestDir::new("q74_pos");
    let parent_dir = tmp.path().join("parent_standalone");
    let direct_dir = tmp.path().join("target_direct_standalone");
    let delta_dir = tmp.path().join("target_delta");
    let expanded_dir = tmp.path().join("target_materialized");

    let graph_ref = Digest::hash_domain("graph", b"ds41-edit");
    let bind_parent = Digest::hash_domain("bind", b"rev0");
    let bind_target = Digest::hash_domain("bind", b"rev1");
    let v0 = Digest::hash_domain("var", b"v0");
    let v1 = Digest::hash_domain("var", b"v1");

    let k_shared = SegmentKey::new("blk.0.shared.up", v0, SegmentRole::Codes, 0, 0);
    let k_e91 = SegmentKey::new("blk.14.expert.91.gate", v0, SegmentRole::Codes, 0, 0);
    let k_e7 = SegmentKey::new("blk.14.expert.7.gate", v0, SegmentRole::Codes, 0, 0);
    let k_new = SegmentKey::new("blk.14.expert.7.corr_a", v1, SegmentRole::CorrectionA, 0, 0);

    let p_shared = vec![0x11_u8; 4096];
    let p_e91 = vec![0x91_u8; 2048];
    let p_e7_old = vec![0x07_u8; 2048];
    let p_e7_new = vec![0x77_u8; 2048];
    let p_corr = vec![0xcc_u8; 512];
    let (w_eng, s_eng) = make_engram_inputs(1, 18);

    // 1. Seal parent standalone (with Engram table).
    let mut pb = PackageBuilder::new("ds41", "rev-0", graph_ref, bind_parent);
    pb.add_segment(
        k_shared.clone(),
        AlignmentTier::DirectIo4K,
        p_shared.clone(),
    )
    .add_segment(k_e91.clone(), AlignmentTier::Regular64, p_e91.clone())
    .add_segment(k_e7.clone(), AlignmentTier::Regular64, p_e7_old)
    .add_engram_table(EngramShardInput {
        layer_id: 1,
        row_count: 18,
        page_bytes: ENGRAM_PAGE_4K,
        weight_bytes: w_eng.clone(),
        scale_bytes: s_eng.clone(),
    });
    let parent_sum = pb.seal(&parent_dir, None).unwrap();

    // 2. Seal direct standalone build of target state.
    let target_segs = vec![
        SegmentInput {
            key: k_shared.clone(),
            alignment: AlignmentTier::DirectIo4K,
            payload: p_shared.clone(),
        },
        SegmentInput {
            key: k_e91.clone(),
            alignment: AlignmentTier::Regular64,
            payload: p_e91.clone(),
        },
        SegmentInput {
            key: k_e7.clone(),
            alignment: AlignmentTier::Regular64,
            payload: p_e7_new.clone(),
        },
        SegmentInput {
            key: k_new.clone(),
            alignment: AlignmentTier::Regular64,
            payload: p_corr.clone(),
        },
    ];
    let mut db = PackageBuilder::new("ds41", "rev-1", graph_ref, bind_target);
    for seg in &target_segs {
        db.add_segment(seg.key.clone(), seg.alignment, seg.payload.clone());
    }
    db.add_engram_table(EngramShardInput {
        layer_id: 1,
        row_count: 18,
        page_bytes: ENGRAM_PAGE_4K,
        weight_bytes: w_eng,
        scale_bytes: s_eng,
    });
    let direct_sum = db.seal(&direct_dir, None).unwrap();

    // 3. Seal delta from parent (must only carry the 2 changed/new segments!).
    let delta_sum = seal_delta_from_parent(
        &parent_dir,
        &delta_dir,
        "ds41",
        "rev-1",
        graph_ref,
        bind_target,
        target_segs,
        &default_caps(),
        &BTreeMap::new(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(delta_sum.segment_count, 2);
    assert_eq!(
        delta_sum.manifest.parent_dependency,
        Some(ParentDependency {
            parent_root_digest: parent_sum.root_digest,
            parent_binding_id: bind_parent,
        })
    );

    // 4. Materialize into parent-free standalone package.
    let exp_sum = materialize_standalone(
        &delta_dir,
        &parent_dir,
        &expanded_dir,
        &default_caps(),
        &BTreeMap::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(exp_sum.manifest.parent_dependency.is_none());
    assert_eq!(exp_sum.manifest.binding_id, direct_sum.manifest.binding_id);
    assert_eq!(
        exp_sum.manifest.index_root_sha256,
        direct_sum.manifest.index_root_sha256
    );
    assert_eq!(exp_sum.root_digest, direct_sum.root_digest);

    // 5. Physically delete parent AND delta directories -> standalone must still load & verify 100%!
    fs::remove_dir_all(&parent_dir).unwrap();
    fs::remove_dir_all(&delta_dir).unwrap();
    assert!(!parent_dir.exists() && !delta_dir.exists());

    let mut handle = VerifiedPackageHandle::open_and_verify(
        &expanded_dir,
        &default_caps(),
        &BTreeMap::new(),
        false,
    )
    .unwrap();
    handle.verify_all_shards_full(None).unwrap();
    assert_eq!(
        handle.read_verified_segment(&k_shared, None).unwrap(),
        p_shared
    );
    assert_eq!(handle.read_verified_segment(&k_e91, None).unwrap(), p_e91);
    assert_eq!(handle.read_verified_segment(&k_e7, None).unwrap(), p_e7_new);
    assert_eq!(handle.read_verified_segment(&k_new, None).unwrap(), p_corr);
    let eng_check = handle.gather_verified_engram_rows(1, &[0, 17]).unwrap();
    assert_eq!(eng_check.rows.len(), 2 * ENGRAM_ROW_BYTES as usize);

    // 6. Verify segment SHA-256 deduplication shrinks physical shard size while remaining verifiable.
    let dedup_dir = tmp.path().join("dedup_pkg");
    let dup_payload = vec![0xee_u8; 4096];
    let mut ddb = PackageBuilder::new("ds41", "rev-dedup", graph_ref, bind_target);
    ddb.with_deduplicate_segments(true)
        .add_segment(
            SegmentKey::new("tie.embed", v0, SegmentRole::Codes, 0, 0),
            AlignmentTier::DirectIo4K,
            dup_payload.clone(),
        )
        .add_segment(
            SegmentKey::new("tie.lm_head", v0, SegmentRole::Codes, 0, 0),
            AlignmentTier::DirectIo4K,
            dup_payload.clone(),
        );
    let dsum = ddb.seal(&dedup_dir, None).unwrap();
    assert_eq!(dsum.total_shard_bytes, 4096);
    let mut dh = VerifiedPackageHandle::open_and_verify(
        &dedup_dir,
        &default_caps(),
        &BTreeMap::new(),
        false,
    )
    .unwrap();
    assert_eq!(
        dh.read_verified_segment(
            &SegmentKey::new("tie.lm_head", v0, SegmentRole::Codes, 0, 0),
            None
        )
        .unwrap(),
        dup_payload
    );
}

pub(super) fn run_q74_neg() {
    let tmp = TempTestDir::new("q74_neg");
    let parent_dir = tmp.path().join("parent_a");
    let wrong_parent_dir = tmp.path().join("parent_b");
    let delta_dir = tmp.path().join("delta");
    let out_dir = tmp.path().join("out");

    let g = Digest::hash_raw(b"graph");
    let b_a = Digest::hash_raw(b"bind-a");
    let b_b = Digest::hash_raw(b"bind-b");
    let v = Digest::hash_raw(b"var");
    let k = SegmentKey::new("w.0", v, SegmentRole::Codes, 0, 0);

    let mut pa = PackageBuilder::new("ds41", "r0", g, b_a);
    pa.add_segment(k.clone(), AlignmentTier::Regular64, vec![1; 64]);
    pa.seal(&parent_dir, None).unwrap();

    let mut pb = PackageBuilder::new("ds41", "r0", g, b_b);
    pb.add_segment(k.clone(), AlignmentTier::Regular64, vec![2; 64]);
    pb.seal(&wrong_parent_dir, None).unwrap();

    seal_delta_from_parent(
        &parent_dir,
        &delta_dir,
        "ds41",
        "r1",
        g,
        Digest::hash_raw(b"bind-target"),
        vec![SegmentInput {
            key: k,
            alignment: AlignmentTier::Regular64,
            payload: vec![3; 64],
        }],
        &default_caps(),
        &BTreeMap::new(),
        None,
        None,
    )
    .unwrap();

    // 1. Missing parent -> CoreError::ArtifactVerify (CLI exit 31).
    let missing_err = materialize_standalone(
        &delta_dir,
        &tmp.path().join("nonexistent_parent"),
        &out_dir,
        &default_caps(),
        &BTreeMap::new(),
        None,
        false,
        None,
    )
    .unwrap_err();
    assert!(matches!(missing_err, CoreError::ArtifactVerify(_)));
    assert_eq!(DELTA_PARENT_VERIFY_EXIT_CODE, 31);

    // 2. Wrong parent root/binding -> CoreError::ArtifactVerify (CLI exit 31).
    let wrong_err = materialize_standalone(
        &delta_dir,
        &wrong_parent_dir,
        &out_dir,
        &default_caps(),
        &BTreeMap::new(),
        None,
        false,
        None,
    )
    .unwrap_err();
    assert!(matches!(wrong_err, CoreError::ArtifactVerify(_)));

    // 3. Incomplete standalone closure against QuantBindingTable -> ClosureIncomplete (exit 58).
    let mut table = QuantBindingTable::new(g);
    let pk = ParamKey {
        source_model_rev: "r0".to_owned(),
        source_content_sha256: Digest::hash_raw(b"src"),
        logical_node_id: "blk.0.ffn".to_owned(),
        layer_idx: Some(0),
        role: ParamRole::MoeGate,
        expert_origin: ExpertOrigin::Routed(0),
        row_range: None,
        col_range: None,
        alias_group: None,
    };
    let missing_cb = Digest::hash_raw(b"missing-codebook");
    table
        .insert_binding(
            "blk.0.e0.gate".to_owned(),
            Binding {
                param_key: pk,
                variant_id: v,
                spec: QuantSpec {
                    format_id: "tv.ds_pair_v1".to_owned(),
                    domain: QuantDomain::Weight,
                    group_size: 32,
                    bits_x100: 200,
                    transform: None,
                    correction: None,
                    residual_stages: 0,
                    codebook_digest: Some(missing_cb),
                },
                residency: ResidencyKind::Resident,
            },
        )
        .unwrap();
    let tid = table.binding_id();
    let mut cb_builder = PackageBuilder::new("ds41", "r0", g, tid);
    cb_builder.with_binding_table(table).add_segment(
        SegmentKey::new("blk.0.e0.gate", v, SegmentRole::Codes, 0, 0),
        AlignmentTier::Regular64,
        vec![9; 64],
    );
    let cl_err = cb_builder
        .seal(&tmp.path().join("incomplete_pkg"), None)
        .unwrap_err();
    assert_eq!(cl_err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
    assert_eq!(cl_err.cli_exit_code(), 58);
}

#[test]
fn t_wave3b_delta_tombstones_multihop_and_engram_streaming() {
    let tmp = TempTestDir::new("wave3b");
    let base_dir = tmp.path().join("base");
    let d1_dir = tmp.path().join("delta1");
    let d2_dir = tmp.path().join("delta2");
    let mat_dir = tmp.path().join("mat_chain");
    let bad_eng_dir = tmp.path().join("bad_eng");

    let g = Digest::hash_raw(b"g-3b");
    let b0 = Digest::hash_raw(b"b-3b-0");
    let b1 = Digest::hash_raw(b"b-3b-1");
    let b2 = Digest::hash_raw(b"b-3b-2");
    let k_keep = SegmentKey::new(
        "blk.0.keep",
        Digest::hash_raw(b"vk"),
        SegmentRole::Codes,
        0,
        0,
    );
    let k_prune = SegmentKey::new(
        "blk.0.prune",
        Digest::hash_raw(b"vp"),
        SegmentRole::Codes,
        0,
        0,
    );
    let k_new = SegmentKey::new(
        "blk.0.new",
        Digest::hash_raw(b"vn"),
        SegmentRole::Codes,
        0,
        0,
    );

    // Oversized Engram input must fail closed with BlockGeometry (A2-C4).
    let (w_eng, s_eng) = make_engram_inputs(0x33, 18);
    let mut bad_w = w_eng.clone();
    bad_w.push(0xAA);
    let mut bad_b = PackageBuilder::new("ds41", "rev-1", g, b0);
    bad_b.add_engram_table(EngramShardInput {
        layer_id: 1,
        row_count: 18,
        page_bytes: ENGRAM_PAGE_4K,
        weight_bytes: bad_w,
        scale_bytes: s_eng.clone(),
    });
    assert_eq!(
        bad_b.seal(&bad_eng_dir, None).unwrap_err().quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    // Seal Standalone base with 2 segments + Engram L1.
    let mut bb = PackageBuilder::new("ds41", "rev-1", g, b0);
    bb.add_segment(k_keep.clone(), AlignmentTier::Regular64, vec![1_u8; 64])
        .add_segment(k_prune.clone(), AlignmentTier::Regular64, vec![2_u8; 64])
        .add_engram_table(EngramShardInput {
            layer_id: 1,
            row_count: 18,
            page_bytes: ENGRAM_PAGE_4K,
            weight_bytes: w_eng,
            scale_bytes: s_eng,
        });
    bb.seal(&base_dir, None).unwrap();

    // Delta 1 prunes `k_prune` and updates `k_keep` (A2-C5 tombstone).
    let d1_segs = vec![SegmentInput {
        key: k_keep.clone(),
        alignment: AlignmentTier::Regular64,
        payload: vec![3_u8; 64],
    }];
    seal_delta_from_parent(
        &base_dir,
        &d1_dir,
        "ds41",
        "rev-1",
        g,
        b1,
        d1_segs,
        &default_caps(),
        &BTreeMap::new(),
        None,
        None,
    )
    .unwrap();

    // Delta 2 stacks on Delta 1 and adds `k_new` (while keeping `k_keep`).
    let d2_segs = vec![
        SegmentInput {
            key: k_keep.clone(),
            alignment: AlignmentTier::Regular64,
            payload: vec![3_u8; 64],
        },
        SegmentInput {
            key: k_new.clone(),
            alignment: AlignmentTier::Regular64,
            payload: vec![4_u8; 64],
        },
    ];
    seal_delta_from_parent(
        &d1_dir,
        &d2_dir,
        "ds41",
        "rev-1",
        g,
        b2,
        d2_segs,
        &default_caps(),
        &BTreeMap::new(),
        None,
        None,
    )
    .unwrap();

    // 2-arg materialize_standalone rejects unmaterialized Delta parent (prevents grandparent loss).
    let err = materialize_standalone(
        &d2_dir,
        &d1_dir,
        &tmp.path().join("bad_2arg"),
        &default_caps(),
        &BTreeMap::new(),
        None,
        false,
        None,
    )
    .unwrap_err();
    assert_eq!(err.cli_exit_code(), 31);

    // Multi-hop materialize_standalone_chain succeeds, strips tombstones, does NOT resurrect k_prune,
    // and streams Engram L1 page-by-page.
    let mat = materialize_standalone_chain(
        &[base_dir.as_path(), d1_dir.as_path(), d2_dir.as_path()],
        &mat_dir,
        &default_caps(),
        &BTreeMap::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(mat.manifest.parent_dependency.is_none());
    assert_eq!(mat.segment_count, 2);

    let mut handle =
        VerifiedPackageHandle::open_and_verify(&mat_dir, &default_caps(), &BTreeMap::new(), false)
            .unwrap();
    handle.verify_all_shards_full(None).unwrap();
    assert_eq!(
        handle.read_verified_segment(&k_keep, None).unwrap(),
        vec![3_u8; 64]
    );
    assert_eq!(
        handle.read_verified_segment(&k_new, None).unwrap(),
        vec![4_u8; 64]
    );
    assert!(handle.qidx().lookup(&k_prune).unwrap().is_none());
    let gathered = handle.gather_verified_engram_rows(1, &[0, 17]).unwrap();
    assert_eq!(gathered.rows.len(), 2 * ENGRAM_ROW_BYTES as usize);
}
