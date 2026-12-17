#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Unit test suite covering `Q64` (`EvidenceAuditBundle`, `QuantVerifyReceipt` anti-simulation /
//! cross-SHA / host-path / SPDX license auditing) and `Q80` (`F12ReleaseIndex` / `f12_index.json`).

use crate::ablation::{AblationId, ParetoPoint};
use crate::receipt_audit::{
    CaseOutcome, DomainReceiptMetric, EvidenceLevel, QUANT_VERIFY_RECEIPT_SCHEMA,
    QuantVerifyReceipt, ReceiptDiscovery, ReceiptHardware, ReceiptIoLedger, ReceiptMemoryLedger,
    ReceiptQualityMetrics, ReceiptStatus, ReleaseScope, ResidencyMode, VerifyNode,
};
use crate::release_index::{
    EvidenceAuditBundle, EvidenceOrigin, F12IndexEntry, F12MatrixKey, F12ReleaseIndex,
    LicenseAttribution, RollbackAnchor,
};
use std::collections::BTreeMap;
use tensvode_quant_calibration::BASELINE_CONTEXT_TOKENS_1M;
use tensvode_quant_core::{Digest, QuantErrorCode};

fn make_valid_receipt(
    receipt_id: &str,
    candidate_sha: Digest,
    node: VerifyNode,
    profile: Option<&str>,
    release_scope: Option<ReleaseScope>,
) -> QuantVerifyReceipt {
    let mut dom = BTreeMap::new();
    dom.insert(
        "prose".to_string(),
        DomainReceiptMetric {
            kl_fp64: 0.012,
            top1_acc: 0.99,
            ppl: 2.84,
        },
    );
    QuantVerifyReceipt {
        schema: QUANT_VERIFY_RECEIPT_SCHEMA.to_string(),
        receipt_id: receipt_id.to_string(),
        candidate_sha256: candidate_sha,
        candidate_git_sha: Some("5f9b1a7000000000000000000000000000000001".to_string()),
        node,
        ds_cases: vec!["DS10".to_string()],
        ablation_cases: vec!["E01".to_string()],
        status: ReceiptStatus::Pass,
        evidence_level: EvidenceLevel::HardwareMeasured,
        model_family: "deepseek-v41-flash-1214".to_string(),
        profile: profile.map(str::to_string),
        release_scope,
        package_root_digest: Some(Digest::hash_domain("pkg", receipt_id.as_bytes())),
        binding_id: Some(Digest::hash_domain("bind", receipt_id.as_bytes())),
        plan_id: Some(Digest::hash_domain("plan", receipt_id.as_bytes())),
        hardware: ReceiptHardware {
            target_id: "apple-m5-max-128gb".to_string(),
            backend: "metal4_nax".to_string(),
            arch_tag: "applegpu_g17s".to_string(),
            device_name: "Apple M5 Max".to_string(),
            queue_completions: 64,
            is_software_rasterizer: false,
            memory_ceiling_bytes: 137_438_953_472,
        },
        discovery: Some(ReceiptDiscovery {
            profile: QUANT_VERIFY_RECEIPT_SCHEMA.to_string(),
            expected_cases: 160,
            discovered_cases: 160,
            unique_match_all_eq_1: true,
            ignored_count: 0,
        }),
        cases: vec![CaseOutcome {
            case_id: "tests::t_q79_pos".to_string(),
            work_order: "Q79".to_string(),
            ds_case: Some("DS10".to_string()),
            acceptance_kind: "quality".to_string(),
            status: ReceiptStatus::Pass,
            expected_exit_code: Some(0),
            observed_exit_code: Some(0),
            elapsed_ms: 42,
            failure_reason: None,
        }],
        quality_metrics: Some(ReceiptQualityMetrics {
            kl_fp64: Some(0.011),
            rev_kl_fp64: Some(0.010),
            top1_acc: Some(0.992),
            top5_acc: Some(0.999),
            delta_nll: Some(0.012),
            delta_nll_ci95_ub: Some(0.019),
            acc_drop_ci95_ub_pp: Some(0.4),
            ppl_total: Some(2.85),
            code_exec_pass_rate: Some(0.98),
            code_exec_drop_pp: Some(0.5),
            bootstrap_resamples: Some(2_000),
            domain_breakdown: dom,
        }),
        memory_ledger: Some(ReceiptMemoryLedger {
            predicted_peak_bytes: 91_000_000_000,
            measured_peak_bytes: 90_500_000_000,
            reserve_bytes: 8_000_000_000,
            ceiling_bytes: 128_000_000_000,
            within_tolerance: true,
        }),
        io_ledger: Some(ReceiptIoLedger {
            residency_mode: ResidencyMode::B,
            engram_page_bytes: 16_384,
            prefetched: 120,
            consumed: 100,
            wasted: 15,
            outstanding: 5,
            bad_pages_blocked: 2,
            bad_data_entered_kernel: 0,
        }),
        blocked_reason: None,
        generated_at_unix: 1_797_450_000,
    }
}

fn full_e01_e07_archives() -> BTreeMap<AblationId, Vec<ParetoPoint>> {
    let mut map = BTreeMap::new();
    for ablation in AblationId::ALL {
        map.insert(
            ablation,
            vec![
                ParetoPoint {
                    label: format!("{}_prod", ablation.as_str()),
                    codec_id: "tv.ds_ih4_swar_v1".to_string(),
                    bpw_index: 2.5,
                    bpw_weights: 2.65,
                    bpw_package: 2.72,
                    delta_nll_ci95_ub: 0.018,
                    code_exec_pass_rate: 0.97,
                    decode_tok_s: 45.0,
                    peak_memory_bytes: 86_000_000_000,
                    release_scope: "production".to_string(),
                },
                ParetoPoint {
                    label: format!("{}_neg_research", ablation.as_str()),
                    codec_id: "tv.ds_pair_v1".to_string(),
                    bpw_index: 1.0,
                    bpw_weights: 1.18,
                    bpw_package: 1.25,
                    delta_nll_ci95_ub: 0.244,
                    code_exec_pass_rate: 0.0,
                    decode_tok_s: 52.0,
                    peak_memory_bytes: 68_000_000_000,
                    release_scope: "research".to_string(),
                },
            ],
        );
    }
    map
}

fn sample_licenses() -> Vec<LicenseAttribution> {
    vec![
        LicenseAttribution {
            component_name: "serde".to_string(),
            spdx_license: "MIT OR Apache-2.0".to_string(),
            copyright_holder: "Erick Tryzelaar & David Tolnay".to_string(),
            notice_included: true,
        },
        LicenseAttribution {
            component_name: "sha2".to_string(),
            spdx_license: "MIT OR Apache-2.0".to_string(),
            copyright_holder: "RustCrypto Developers".to_string(),
            notice_included: true,
        },
    ]
}

fn make_f12_fixture(
    cand_sha: Digest,
) -> (
    Vec<QuantVerifyReceipt>,
    Vec<F12IndexEntry>,
    Vec<RollbackAnchor>,
) {
    let r1_pkg = Digest::hash_domain("pkg_root", b"ds41_r1");
    let r3_pkg = Digest::hash_domain("pkg_root", b"ds41_r3");
    let r4_pkg = Digest::hash_domain("pkg_root", b"ds41_r4");

    let mut r1_rec = make_valid_receipt(
        "rcpt_v08_r1",
        cand_sha,
        VerifyNode::V08,
        Some("R1"),
        Some(ReleaseScope::Production),
    );
    r1_rec.package_root_digest = Some(r1_pkg);
    if let Some(ref mut qm) = r1_rec.quality_metrics {
        qm.delta_nll = Some(0.0);
        qm.delta_nll_ci95_ub = Some(0.0);
        qm.acc_drop_ci95_ub_pp = Some(0.0);
        qm.code_exec_drop_pp = Some(0.0);
    }
    let mut r3_rec = make_valid_receipt(
        "rcpt_v08_r3",
        cand_sha,
        VerifyNode::V08,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    r3_rec.package_root_digest = Some(r3_pkg);
    let mut r4_rec = make_valid_receipt(
        "rcpt_v06_r4",
        cand_sha,
        VerifyNode::V06,
        Some("R4"),
        Some(ReleaseScope::Research),
    );
    r4_rec.package_root_digest = Some(r4_pkg);
    if let Some(ref mut qm) = r4_rec.quality_metrics {
        qm.delta_nll = Some(0.178);
        qm.delta_nll_ci95_ub = Some(0.190);
        qm.acc_drop_ci95_ub_pp = Some(6.5);
        qm.code_exec_pass_rate = Some(0.0);
        qm.code_exec_drop_pp = Some(100.0);
    }

    let anchors = vec![RollbackAnchor {
        anchor_id: "ds41_r1_unedited_anchor".to_string(),
        package_root_digest: r1_pkg,
        verified_cold_start: true,
    }];

    let entries = vec![
        F12IndexEntry {
            key: F12MatrixKey {
                model_rev: "ds41-flash-1214".to_string(),
                edit_rev: 0,
                package_root_digest: r1_pkg,
                codec_id: "tv.ds_mxfp4_v1".to_string(),
                residency_mode: ResidencyMode::B,
                device_target: "apple-m5-max-128gb".to_string(),
                context_tokens: BASELINE_CONTEXT_TOKENS_1M,
                concurrency_slots: 4,
                branch_capabilities: vec![
                    "tv.ds41.text.v1".to_string(),
                    "tv.engram.pages.v1".to_string(),
                ],
            },
            profile: "R1".to_string(),
            release_scope: ReleaseScope::Production,
            receipt_id: "rcpt_v08_r1".to_string(),
            candidate_sha256: cand_sha,
            evidence_origin: EvidenceOrigin::LocalVerifiedReceipt,
            delta_nll_ci95_ub: 0.0,
            code_exec_drop_pp: 0.0,
            rollback_target_digest: Some(r1_pkg),
        },
        F12IndexEntry {
            key: F12MatrixKey {
                model_rev: "ds41-flash-1214".to_string(),
                edit_rev: 1,
                package_root_digest: r3_pkg,
                codec_id: "tv.ds_ih4_swar_v1".to_string(),
                residency_mode: ResidencyMode::B,
                device_target: "apple-m5-max-128gb".to_string(),
                context_tokens: BASELINE_CONTEXT_TOKENS_1M,
                concurrency_slots: 8,
                branch_capabilities: vec![
                    "tv.ds41.text.v1".to_string(),
                    "tv.engram.pages.v1".to_string(),
                    "tv.ds_ih4_swar_v1".to_string(),
                ],
            },
            profile: "R3".to_string(),
            release_scope: ReleaseScope::Production,
            receipt_id: "rcpt_v08_r3".to_string(),
            candidate_sha256: cand_sha,
            evidence_origin: EvidenceOrigin::LocalVerifiedReceipt,
            delta_nll_ci95_ub: 0.019,
            code_exec_drop_pp: 0.5,
            rollback_target_digest: Some(r1_pkg),
        },
        F12IndexEntry {
            key: F12MatrixKey {
                model_rev: "ds41-flash-1214".to_string(),
                edit_rev: 0,
                package_root_digest: r4_pkg,
                codec_id: "tv.ds_ih4_swar_v1".to_string(),
                residency_mode: ResidencyMode::B,
                device_target: "apple-m5-max-128gb".to_string(),
                context_tokens: BASELINE_CONTEXT_TOKENS_1M,
                concurrency_slots: 1,
                branch_capabilities: vec!["tv.ds41.text.v1".to_string()],
            },
            profile: "R4".to_string(),
            release_scope: ReleaseScope::Research,
            receipt_id: "rcpt_v06_r4".to_string(),
            candidate_sha256: cand_sha,
            evidence_origin: EvidenceOrigin::LocalVerifiedReceipt,
            delta_nll_ci95_ub: 0.190,
            code_exec_drop_pp: 100.0,
            rollback_target_digest: None,
        },
    ];
    (vec![r1_rec, r3_rec, r4_rec], entries, anchors)
}

pub(crate) fn run_q64_pos() {
    let cand_sha = Digest::hash_domain("candidate_sha", b"frozen_5f9b1a7");
    let (receipts, entries, anchors) = make_f12_fixture(cand_sha);
    let f12_index =
        F12ReleaseIndex::build_and_verify(cand_sha, &entries, &receipts, anchors).unwrap();

    let b1 = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        receipts.clone(),
        full_e01_e07_archives(),
        sample_licenses(),
        Some(f12_index.clone()),
        true,
    )
    .unwrap();

    let b2 = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        receipts,
        full_e01_e07_archives(),
        sample_licenses(),
        Some(f12_index),
        true,
    )
    .unwrap();

    assert_eq!(b1.bundle_digest, b2.bundle_digest);
    let json = serde_json::to_string(&b1).unwrap();
    let parsed: EvidenceAuditBundle = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.bundle_digest, b1.bundle_digest);
}

pub(crate) fn run_q64_neg() {
    let cand_sha = Digest::hash_domain("candidate_sha", b"frozen_5f9b1a7");
    let other_sha = Digest::hash_domain("candidate_sha", b"different_sha_999");

    // 1. Cross-SHA receipt splicing -> MerkleVerifyFailed (exit 62).
    let spliced_receipts = vec![
        make_valid_receipt(
            "r_ok",
            cand_sha,
            VerifyNode::V06,
            Some("R3"),
            Some(ReleaseScope::Production),
        ),
        make_valid_receipt(
            "r_spliced",
            other_sha,
            VerifyNode::V08,
            Some("R3"),
            Some(ReleaseScope::Production),
        ),
    ];
    let err_splice = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        spliced_receipts,
        full_e01_e07_archives(),
        sample_licenses(),
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_splice.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(err_splice.cli_exit_code(), 62);

    // 2. SIMULATED receipt marked PASS -> KernelUnsupported (exit 60).
    let mut sim_rec = make_valid_receipt(
        "r_sim",
        cand_sha,
        VerifyNode::V04,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    sim_rec.evidence_level = EvidenceLevel::Simulated;
    let err_sim = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        vec![sim_rec],
        full_e01_e07_archives(),
        sample_licenses(),
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_sim.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_sim.cli_exit_code(), 60);

    // Software rasterizer (SwiftShader) marked PASS -> KernelUnsupported (exit 60).
    let mut swift_rec = make_valid_receipt(
        "r_swift",
        cand_sha,
        VerifyNode::V04,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    swift_rec.hardware.device_name = "Google SwiftShader Vulkan".to_string();
    let err_swift = swift_rec.validate().unwrap_err();
    assert_eq!(
        err_swift.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_swift.cli_exit_code(), 60);

    // 3. Host-path privacy leak -> ClosureIncomplete (exit 58).
    let mut leak_rec = make_valid_receipt(
        "r_ok",
        cand_sha,
        VerifyNode::V06,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    leak_rec.cases[0].failure_reason = Some("failed at /Users/nn/private/weights.tvq".to_string());
    let err_leak = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        vec![leak_rec],
        full_e01_e07_archives(),
        sample_licenses(),
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_leak.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_leak.cli_exit_code(), 58);

    // 4. Missing license notice attribution -> ClosureIncomplete (exit 58).
    let mut bad_lic = sample_licenses();
    bad_lic[0].notice_included = false;
    let err_lic = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        vec![make_valid_receipt(
            "r_ok",
            cand_sha,
            VerifyNode::V06,
            Some("R3"),
            Some(ReleaseScope::Production),
        )],
        full_e01_e07_archives(),
        bad_lic,
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_lic.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_lic.cli_exit_code(), 58);

    // 5. Missing E07 ablation archive -> ClosureIncomplete (exit 58).
    let mut incomplete_abl = full_e01_e07_archives();
    incomplete_abl.remove(&AblationId::E07UltraLowBitStress);
    let err_abl = EvidenceAuditBundle::audit_and_seal(
        cand_sha,
        "release/5f9b1a7",
        vec![make_valid_receipt(
            "r_ok",
            cand_sha,
            VerifyNode::V06,
            Some("R3"),
            Some(ReleaseScope::Production),
        )],
        incomplete_abl,
        sample_licenses(),
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_abl.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_abl.cli_exit_code(), 58);
}

pub(crate) fn run_q80_pos() {
    let cand_sha = Digest::hash_domain("candidate_sha", b"ds41_release_sha");
    let (receipts, entries, anchors) = make_f12_fixture(cand_sha);

    let idx1 =
        F12ReleaseIndex::build_and_verify(cand_sha, &entries, &receipts, anchors.clone()).unwrap();
    let idx2 = F12ReleaseIndex::build_and_verify(cand_sha, &entries, &receipts, anchors).unwrap();

    assert_eq!(idx1.index_digest, idx2.index_digest);
    assert_eq!(idx1.production_entries.len(), 2);
    assert_eq!(idx1.research_entries.len(), 1);
    assert!(
        idx1.production_entries
            .iter()
            .all(|e| e.release_scope == ReleaseScope::Production)
    );
    assert!(
        idx1.research_entries
            .iter()
            .all(|e| e.release_scope == ReleaseScope::Research)
    );

    let json = serde_json::to_string(&idx1).unwrap();
    let parsed: F12ReleaseIndex = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.index_digest, idx1.index_digest);
}

pub(crate) fn run_q80_neg() {
    let cand_sha = Digest::hash_domain("candidate_sha", b"ds41_release_sha");
    let (receipts, entries, anchors) = make_f12_fixture(cand_sha);

    // 1. Citing external model-card numbers instead of local receipts -> DomainMismatch (exit 54).
    let mut ext_entries = entries.clone();
    ext_entries[1].evidence_origin = EvidenceOrigin::ExternalModelCard;
    let err_ext =
        F12ReleaseIndex::build_and_verify(cand_sha, &ext_entries, &receipts, anchors.clone())
            .unwrap_err();
    assert_eq!(err_ext.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_ext.cli_exit_code(), 54);

    // 2. Authorizing R4 (delta_nll_ci95_ub = 0.190 > 0.03) as Production -> LossyNotAuthorized (exit 59).
    let mut promote_r4 = entries.clone();
    promote_r4[2].release_scope = ReleaseScope::Production;
    promote_r4[2].rollback_target_digest = Some(anchors[0].package_root_digest);
    let err_prom =
        F12ReleaseIndex::build_and_verify(cand_sha, &promote_r4, &receipts, anchors.clone())
            .unwrap_err();
    assert_eq!(
        err_prom.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(err_prom.cli_exit_code(), 59);

    // 3. Cross-SHA entry splicing -> MerkleVerifyFailed (exit 62).
    let mut spliced = entries.clone();
    spliced[0].candidate_sha256 = Digest::hash_domain("other", b"mismatch");
    let err_sha = F12ReleaseIndex::build_and_verify(cand_sha, &spliced, &receipts, anchors.clone())
        .unwrap_err();
    assert_eq!(
        err_sha.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(err_sha.cli_exit_code(), 62);

    // 4. Production entry missing verified rollback anchor -> ClosureIncomplete (exit 58).
    let mut no_rollback = entries.clone();
    no_rollback[1].rollback_target_digest = None;
    let err_rb =
        F12ReleaseIndex::build_and_verify(cand_sha, &no_rollback, &receipts, anchors.clone())
            .unwrap_err();
    assert_eq!(err_rb.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
    assert_eq!(err_rb.cli_exit_code(), 58);

    // 5. Wave-1 audit hardening: NaN metrics, missing quality_metrics, failed child case,
    // mismatched F12 entry metrics, static_only receipt backing, and tampered index_digest.
    let mut nan_rec = make_valid_receipt(
        "r_nan",
        cand_sha,
        VerifyNode::V08,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    nan_rec.quality_metrics.as_mut().unwrap().delta_nll_ci95_ub = Some(f64::NAN);
    assert_eq!(
        nan_rec.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let mut none_qm_rec = make_valid_receipt(
        "r_none_qm",
        cand_sha,
        VerifyNode::V08,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    none_qm_rec.quality_metrics = None;
    assert_eq!(
        none_qm_rec.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );

    let mut failed_case_rec = make_valid_receipt(
        "r_bad_case",
        cand_sha,
        VerifyNode::V08,
        Some("R3"),
        Some(ReleaseScope::Production),
    );
    failed_case_rec.cases[0].status = ReceiptStatus::Blocked;
    assert_eq!(
        failed_case_rec.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );

    let mut bad_metric_entries = entries.clone();
    bad_metric_entries[1].delta_nll_ci95_ub = 0.001; // disagrees with rcpt_v08_r3 (0.019)
    assert_eq!(
        F12ReleaseIndex::build_and_verify(
            cand_sha,
            &bad_metric_entries,
            &receipts,
            anchors.clone()
        )
        .unwrap_err()
        .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    let mut tampered_idx =
        F12ReleaseIndex::build_and_verify(cand_sha, &entries, &receipts, anchors).unwrap();
    tampered_idx.index_digest = Digest::hash_domain("tampered", b"fake");
    assert_eq!(
        EvidenceAuditBundle::audit_and_seal(
            cand_sha,
            "release/5f9b1a7",
            receipts,
            full_e01_e07_archives(),
            sample_licenses(),
            Some(tampered_idx),
            true,
        )
        .unwrap_err()
        .quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
}
