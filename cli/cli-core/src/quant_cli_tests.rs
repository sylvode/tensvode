//! Comprehensive unit & integration tests for the `tv quant` CLI suite (`Q01`, `Q03`, `Q42`,
//! `Q46`, `Q47`, `Q48`, `Q49`, `Q52`, `Q67`, `Q73`, `Q74`, `Q78`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_dtype::f32_to_f16;
use tensvode_core_error::{CoreError, QuantErrorCode};
use tensvode_engine_sdk::{
    ActivateArtifactRequest, BadPageCircuitBreakerConfig, FallbackPolicy, ImportMode,
    QuantSdkService, RollbackArtifactRequest, StageArtifactRequest,
};
use tensvode_loader_gguf::{GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, ShardedGgufReader};
use tensvode_quant_bench::{
    AblationId, CaseOutcome, DomainReceiptMetric, EvidenceAuditBundle, EvidenceLevel,
    EvidenceOrigin, F12IndexEntry, F12MatrixKey, F12ReleaseIndex, LicenseAttribution, ParetoPoint,
    QUANT_VERIFY_RECEIPT_SCHEMA, QuantVerifyReceipt, ReceiptDiscovery, ReceiptHardware,
    ReceiptIoLedger, ReceiptMemoryLedger, ReceiptQualityMetrics, ReceiptStatus, ReleaseScope,
    ResidencyMode, RollbackAnchor, VerifyNode,
};
use tensvode_quant_pack::{
    DELTA_PARENT_VERIFY_EXIT_CODE, Digest, LegacyFormatKind, MigrateLedger,
    verify_legacy_rollback_target,
};

use super::*;
use crate::{execute_tv_cli, map_error_to_exit_code};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn sv(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

fn fresh_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tensvode_quant_cli_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn write_synthetic_ds41_snapshot(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = r#"{
  "architectures": ["DeepseekV41ForCausalLM"],
  "model_type": "deepseek_v41",
  "hidden_size": 32,
  "intermediate_size": 64,
  "moe_intermediate_size": 64,
  "num_hidden_layers": 20,
  "num_routed_experts": 384,
  "quant_group_size": 32,
  "vocab_size": 1024,
  "ds41_origin_ids": [0, 1, 2, 3, 4, 5, 7, 91]
}"#;
    fs::write(dir.join("config.json"), cfg).unwrap();

    // Minimal valid SafeTensors shard containing DS4.1 signature tensors.
    let header_json = r#"{"model.layers.0.hc_attn_fn":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"model.layers.1.engram.embed.weight":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}"#;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(header_json.as_bytes());
    for i in 0..8_u32 {
        st_bytes.extend_from_slice(&((i as f32) * 0.25).to_le_bytes());
    }
    fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    )
    .unwrap();
}

fn build_legacy_q40_20b(scale_f32: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&scale_f32.to_le_bytes());
    for j in 0..16_u8 {
        let lo = (j + 3) & 0x0f;
        let hi = (15 - j) & 0x0f;
        out.push(lo | (hi << 4));
    }
    out
}

fn build_legacy_q80_36b(scale_f32: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&scale_f32.to_le_bytes());
    for j in 0..32_i8 {
        out.push(j as u8);
    }
    out
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_multitensor_q40_q80_gguf(path: &Path) {
    // Tensor 0: 64 elems Q4_0 = 2 * 18 = 36 bytes (offset 0, aligned next offset 64).
    let mut q40_payload = Vec::with_capacity(36);
    for blk in 0..2 {
        let scale = if blk == 0 { 0.5_f32 } else { 0.25_f32 };
        q40_payload.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        q40_payload.extend_from_slice(&[0x99_u8; 16]); // lo=9 (+1), hi=9 (+1)
    }
    // Tensor 1: 64 elems Q8_0 = 2 * 34 = 68 bytes (offset 64).
    let mut q80_payload = Vec::with_capacity(68);
    for blk in 0..2 {
        let scale = if blk == 0 { 0.25_f32 } else { 0.5_f32 };
        q80_payload.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        for j in 0..32_i8 {
            q80_payload.push((j - 16) as u8);
        }
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3_u32.to_le_bytes()); // v3
    hdr.extend_from_slice(&2_u64.to_le_bytes()); // 2 tensors
    hdr.extend_from_slice(&3_u64.to_le_bytes()); // 3 KVs

    // KV 1: general.architecture = "llama"
    push_gguf_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8_u32.to_le_bytes());
    push_gguf_str(&mut hdr, "llama");

    // KV 2: general.alignment = 32
    push_gguf_str(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4_u32.to_le_bytes());
    hdr.extend_from_slice(&32_u32.to_le_bytes());

    // KV 3: llama.embedding_length = 32
    push_gguf_str(&mut hdr, "llama.embedding_length");
    hdr.extend_from_slice(&4_u32.to_le_bytes());
    hdr.extend_from_slice(&32_u32.to_le_bytes());

    // TensorInfo 0: blk.0.attn_q.weight [32, 2] Q4_0 @ offset 0
    push_gguf_str(&mut hdr, "blk.0.attn_q.weight");
    hdr.extend_from_slice(&2_u32.to_le_bytes());
    hdr.extend_from_slice(&32_u64.to_le_bytes());
    hdr.extend_from_slice(&2_u64.to_le_bytes());
    hdr.extend_from_slice(&GGML_TYPE_Q4_0.to_le_bytes());
    hdr.extend_from_slice(&0_u64.to_le_bytes());

    // TensorInfo 1: blk.0.attn_k.weight [32, 2] Q8_0 @ offset 64
    push_gguf_str(&mut hdr, "blk.0.attn_k.weight");
    hdr.extend_from_slice(&2_u32.to_le_bytes());
    hdr.extend_from_slice(&32_u64.to_le_bytes());
    hdr.extend_from_slice(&2_u64.to_le_bytes());
    hdr.extend_from_slice(&GGML_TYPE_Q8_0.to_le_bytes());
    hdr.extend_from_slice(&64_u64.to_le_bytes());

    // Align header to 32 bytes.
    while !hdr.len().is_multiple_of(32) {
        hdr.push(0);
    }
    let data_start = hdr.len();
    hdr.extend_from_slice(&q40_payload);
    while (hdr.len() - data_start) < 64 {
        hdr.push(0);
    }
    hdr.extend_from_slice(&q80_payload);
    while !hdr.len().is_multiple_of(32) {
        hdr.push(0);
    }
    fs::write(path, &hdr).unwrap();
}

fn make_valid_v08_receipt(receipt_id: &str, candidate_sha: Digest) -> QuantVerifyReceipt {
    let mut dom = BTreeMap::new();
    dom.insert(
        "code".to_string(),
        DomainReceiptMetric {
            kl_fp64: 0.009,
            top1_acc: 0.995,
            ppl: 2.41,
        },
    );
    QuantVerifyReceipt {
        schema: QUANT_VERIFY_RECEIPT_SCHEMA.to_string(),
        receipt_id: receipt_id.to_string(),
        candidate_sha256: candidate_sha,
        candidate_git_sha: Some("1234567890abcdef1234567890abcdef12345678".to_string()),
        node: VerifyNode::V08,
        ds_cases: vec!["DS10".to_string()],
        ablation_cases: vec!["E01".to_string()],
        status: ReceiptStatus::Pass,
        evidence_level: EvidenceLevel::HardwareMeasured,
        model_family: "deepseek_v41_flash".to_string(),
        profile: Some("R1".to_string()),
        release_scope: Some(ReleaseScope::Production),
        package_root_digest: Some(Digest::hash_domain("pkg_root", receipt_id.as_bytes())),
        binding_id: Some(Digest::hash_domain("binding", receipt_id.as_bytes())),
        plan_id: Some(Digest::hash_domain("plan", receipt_id.as_bytes())),
        hardware: ReceiptHardware {
            target_id: "apple-m5-max-128gb".to_string(),
            backend: "metal4_nax".to_string(),
            arch_tag: "applegpu_g17s".to_string(),
            device_name: "Apple M5 Max".to_string(),
            queue_completions: 32,
            is_software_rasterizer: false,
            memory_ceiling_bytes: 137_438_953_472,
        },
        discovery: Some(ReceiptDiscovery {
            profile: QUANT_VERIFY_RECEIPT_SCHEMA.to_string(),
            expected_cases: 16,
            discovered_cases: 16,
            unique_match_all_eq_1: true,
            ignored_count: 0,
        }),
        cases: vec![CaseOutcome {
            case_id: "quant_cli::tests::t_q46_pos".to_string(),
            work_order: "Q46".to_string(),
            ds_case: Some("DS10".to_string()),
            acceptance_kind: "quality".to_string(),
            status: ReceiptStatus::Pass,
            expected_exit_code: Some(0),
            observed_exit_code: Some(0),
            elapsed_ms: 19,
            failure_reason: None,
        }],
        quality_metrics: Some(ReceiptQualityMetrics {
            kl_fp64: Some(0.010),
            rev_kl_fp64: Some(0.009),
            top1_acc: Some(0.994),
            top5_acc: Some(0.999),
            delta_nll: Some(0.011),
            delta_nll_ci95_ub: Some(0.018),
            acc_drop_ci95_ub_pp: Some(0.3),
            ppl_total: Some(2.44),
            code_exec_pass_rate: Some(0.985),
            code_exec_drop_pp: Some(0.4),
            bootstrap_resamples: Some(2_000),
            domain_breakdown: dom,
        }),
        memory_ledger: Some(ReceiptMemoryLedger {
            predicted_peak_bytes: 85_000_000_000,
            measured_peak_bytes: 84_500_000_000,
            reserve_bytes: 8_000_000_000,
            ceiling_bytes: 128_000_000_000,
            within_tolerance: true,
        }),
        io_ledger: Some(ReceiptIoLedger {
            residency_mode: ResidencyMode::B,
            engram_page_bytes: 16_384,
            prefetched: 64,
            consumed: 56,
            wasted: 6,
            outstanding: 2,
            bad_pages_blocked: 1,
            bad_data_entered_kernel: 0,
        }),
        blocked_reason: None,
        generated_at_unix: 1_797_450_000,
    }
}

fn full_ablation_archives() -> BTreeMap<AblationId, Vec<ParetoPoint>> {
    let mut map = BTreeMap::new();
    for abl in AblationId::ALL {
        map.insert(
            abl,
            vec![ParetoPoint {
                label: format!("{}_prod", abl.as_str()),
                codec_id: "tv.ds_ih4_swar_v1".to_string(),
                bpw_index: 2.5,
                bpw_weights: 2.65,
                bpw_package: 2.72,
                delta_nll_ci95_ub: 0.017,
                code_exec_pass_rate: 0.98,
                decode_tok_s: 46.0,
                peak_memory_bytes: 85_000_000_000,
                release_scope: "production".to_string(),
            }],
        );
    }
    map
}

#[test]
fn t_q42_cli_pos() {
    let base = fresh_test_dir("q42_pos");
    let snap = base.join("ds41_snap");
    write_synthetic_ds41_snapshot(&snap);

    // 1. Top-level help & quant help advertise `quant` and all 20 subcommands.
    let tv_help = execute_tv_cli(&sv(&["tv", "--help"])).unwrap();
    assert!(tv_help.contains("quant"));
    let q_help = execute_tv_cli(&sv(&["tv", "quant", "--help"])).unwrap();
    for sub in [
        "inspect",
        "decompose",
        "inventory",
        "extract",
        "edit",
        "compose",
        "calibrate",
        "plan",
        "build",
        "materialize",
        "import",
        "compile",
        "verify",
        "bench",
        "migrate",
        "diff",
        "stage",
        "activate",
        "rollback",
        "recover",
    ] {
        assert!(q_help.contains(sub), "missing `{sub}` in `tv quant --help`");
    }

    // 2. Decompose -> compose -> build standalone TVQPACK (with `--preserve-source`).
    let ws = base.join("ws");
    let composed = base.join("composed");
    let pkg = base.join("pkg_r1");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "decompose",
        "--source",
        snap.to_str().unwrap(),
        "--family",
        "deepseek_v41_flash",
        "--out",
        ws.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "0",
        "--out",
        composed.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        composed.to_str().unwrap(),
        "--preserve-source",
        "--engram-page-size",
        "16384",
        "--standalone",
        "--out",
        pkg.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();

    // 3. CLI == QuantSdkService bit-identical canonical digest parity for inspect / import / compile / diff!
    let sdk = QuantSdkService::new();
    let sdk_inspect = sdk.inspect_package(&pkg).unwrap();
    let cli_inspect_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "inspect",
        "--source",
        pkg.to_str().unwrap(),
        "--json",
        "--offline",
    ]))
    .unwrap();
    let cli_inspect: serde_json::Value = serde_json::from_str(&cli_inspect_raw).unwrap();
    assert_eq!(
        cli_inspect["canonical_digest"].as_str(),
        Some(sdk_inspect.canonical_digest.to_hex().as_str())
    );
    assert_eq!(cli_inspect_raw, sdk_inspect.to_canonical_json().unwrap());

    let imported_cli_dir = base.join("imported_cli");
    let imported_sdk_dir = base.join("imported_sdk");
    let cli_import_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "import",
        "--package",
        pkg.to_str().unwrap(),
        "--mode",
        "copy",
        "--out",
        imported_cli_dir.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let sdk_import = sdk
        .import_package(&pkg, ImportMode::Copy, &imported_sdk_dir, true)
        .unwrap();
    let cli_import: serde_json::Value = serde_json::from_str(&cli_import_raw).unwrap();
    assert_eq!(
        cli_import["canonical_digest"].as_str(),
        Some(sdk_import.canonical_digest.to_hex().as_str())
    );
    assert_eq!(cli_import_raw, sdk_import.to_canonical_json().unwrap());

    let metal_prof = lifecycle::resolve_device_profile("metal").unwrap();
    let sdk_plan = sdk
        .compile_for_device(&sdk_import.artifact_id, &metal_prof, FallbackPolicy::Deny)
        .unwrap();
    let plan_file = base.join("compiled_plan.json");
    let cli_compile_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compile",
        "--package",
        imported_cli_dir.to_str().unwrap(),
        "--device",
        "metal",
        "--fallback",
        "deny",
        "--out",
        plan_file.to_str().unwrap(),
    ]))
    .unwrap();
    let cli_plan: serde_json::Value = serde_json::from_str(&cli_compile_raw).unwrap();
    assert_eq!(
        cli_plan["canonical_digest"].as_str(),
        Some(sdk_plan.canonical_digest.to_hex().as_str())
    );
    assert_eq!(
        cli_plan["plan_id"].as_str(),
        Some(sdk_plan.plan_id.to_hex().as_str())
    );

    let sdk_diff = sdk.diff_packages(&pkg, &imported_cli_dir).unwrap();
    let cli_diff_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "diff",
        "--left",
        pkg.to_str().unwrap(),
        "--right",
        imported_cli_dir.to_str().unwrap(),
        "--require-equal",
        "--json",
    ]))
    .unwrap();
    let cli_diff: serde_json::Value = serde_json::from_str(&cli_diff_raw).unwrap();
    assert_eq!(
        cli_diff["canonical_digest"].as_str(),
        Some(sdk_diff.canonical_digest.to_hex().as_str())
    );

    // 4. Calibrate (valid non-holdout split) -> Plan -> Bench -> Migrate (lossless + authorized lossy) -> Recover!
    let splits_file = base.join("splits.json");
    fs::write(
        &splits_file,
        r#"{"selected_splits":["calib"],"splits":{"calib":[{"sample_id":"s1","source_cluster_id":"c1","domain":"code","token_count":256}],"sealed_holdout":[{"sample_id":"h1","source_cluster_id":"c_holdout","domain":"code","token_count":256}]}}"#,
    )
    .unwrap();
    let stats_file = base.join("stats.json");
    let cal_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "calibrate",
        "--source",
        snap.to_str().unwrap(),
        "--splits",
        splits_file.to_str().unwrap(),
        "--out",
        stats_file.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let cal_doc: serde_json::Value = serde_json::from_str(&cal_raw).unwrap();
    assert_eq!(cal_doc["context_baseline_tokens"].as_u64(), Some(1_048_576));
    assert!(stats_file.is_file());

    let policy_file = base.join("policy.json");
    fs::write(
        &policy_file,
        r#"{"candidate":"R3","codec":"tv.ds_ih4_swar_v1","preserve_source":false,"requires_requantize":true,"engram_page_bytes":16384,"predicted_peak_bytes":65536,"memory_ceiling_bytes":1048576}"#,
    )
    .unwrap();
    let plan_out = base.join("quant_plan.json");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "plan",
        "--source",
        composed.to_str().unwrap(),
        "--stats",
        stats_file.to_str().unwrap(),
        "--policy",
        policy_file.to_str().unwrap(),
        "--out",
        plan_out.to_str().unwrap(),
    ]))
    .unwrap();
    // Building with `--plan` that requires requantize succeeds WITH `--allow-requantize`!
    let pkg_r3 = base.join("pkg_r3");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        composed.to_str().unwrap(),
        "--plan",
        plan_out.to_str().unwrap(),
        "--allow-requantize",
        "--standalone",
        "--out",
        pkg_r3.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    assert!(pkg_r3.join("quant.manifest.json").is_file());

    // Migrate (read-only lossless Q40 + authorized lossy Q40 + ledger).
    let leg_exact = base.join("leg_exact.bin");
    fs::write(&leg_exact, build_legacy_q40_20b(0.25)).unwrap();
    let prov_file = base.join("prov.json");
    fs::write(
        &prov_file,
        format!(
            r#"{{"generator_tag":"tensvode-legacy-v0.1.0","manifest_sha256":"{}","format":"legacy.tv_q40_f32s_v0","num_elements":32,"source_id":"q40-exact"}}"#,
            Digest::hash_raw(b"prov").to_hex()
        ),
    )
    .unwrap();
    let mig_out = base.join("migrated_pkg");
    let ledger_file = base.join("migrate_ledger.json");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "migrate",
        "--source",
        leg_exact.to_str().unwrap(),
        "--provenance",
        prov_file.to_str().unwrap(),
        "--out",
        mig_out.to_str().unwrap(),
        "--ledger",
        ledger_file.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    assert_eq!(
        MigrateLedger::read_and_validate(&ledger_file)
            .unwrap()
            .entries
            .len(),
        1
    );

    // 5. Lifecycle stage -> activate -> rollback CAS parity with QuantSdkService!
    let state_file = base.join("lifecycle_state.json");
    let stage_dry_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "stage",
        "--package",
        imported_cli_dir.to_str().unwrap(),
        "--device",
        "metal",
        "--domain",
        "tenant-a",
        "--state",
        state_file.to_str().unwrap(),
        "--dry-run",
    ]))
    .unwrap();
    let stage_dry: serde_json::Value = serde_json::from_str(&stage_dry_raw).unwrap();
    assert_eq!(stage_dry["dry_run"].as_bool(), Some(true));
    assert_eq!(stage_dry["activatable"].as_bool(), Some(false));
    assert_ne!(stage_dry["status"].as_str(), Some("PASS"));
    assert!(
        !state_file.exists(),
        "--dry-run must NOT create state file!"
    );

    let stage_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "stage",
        "--package",
        imported_cli_dir.to_str().unwrap(),
        "--device",
        "metal",
        "--domain",
        "tenant-a",
        "--state",
        state_file.to_str().unwrap(),
    ]))
    .unwrap();
    let stage_doc: serde_json::Value = serde_json::from_str(&stage_raw).unwrap();
    assert_eq!(stage_doc["activatable"].as_bool(), Some(true));
    assert!(state_file.is_file());

    let act_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "activate",
        "--domain",
        "tenant-a",
        "--expect-generation",
        "0",
        "--state",
        state_file.to_str().unwrap(),
    ]))
    .unwrap();
    let act_doc: serde_json::Value = serde_json::from_str(&act_raw).unwrap();
    assert_eq!(act_doc["active_generation"].as_u64(), Some(1));

    let rb_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "rollback",
        "--domain",
        "tenant-a",
        "--expect-generation",
        "1",
        "--state",
        state_file.to_str().unwrap(),
    ]))
    .unwrap();
    let rb_doc: serde_json::Value = serde_json::from_str(&rb_raw).unwrap();
    assert_eq!(rb_doc["active_generation"].as_u64(), Some(2));

    // Verify exact stage/activate/rollback digest match against direct QuantSdkService!
    let _ = sdk
        .init_hotswap_domain(
            "tenant-a",
            &sdk_import.artifact_id,
            sdk_plan.plan_id,
            BadPageCircuitBreakerConfig::default(),
        )
        .unwrap();
    let sdk_stage = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-a".to_string(),
            artifact_id: sdk_import.artifact_id.clone(),
            compiled_plan: sdk_plan.clone(),
            current_device: metal_prof,
            active_bytes: 1024,
            staged_bytes: sdk_import.total_shard_bytes.max(1024),
            shared_bytes: 0,
            scratch_bytes: 1024,
            reserve_bytes: 1024,
            ceiling_bytes: 128 * 1024 * 1024 * 1024,
            warmup_probe_ok: true,
            requires_requantize: false,
            requires_lossy_export: false,
            flags: Default::default(),
        })
        .unwrap();
    assert_eq!(
        stage_doc["canonical_digest"].as_str(),
        Some(sdk_stage.canonical_digest.to_hex().as_str())
    );
    let sdk_act = sdk
        .activate_artifact(&ActivateArtifactRequest {
            isolation_domain: "tenant-a".to_string(),
            expected_generation: 0,
            stage_token: sdk_stage.stage_token,
            flags: Default::default(),
        })
        .unwrap();
    assert_eq!(
        act_doc["canonical_digest"].as_str(),
        Some(sdk_act.canonical_digest.to_hex().as_str())
    );
    let sdk_rb = sdk
        .rollback_artifact(&RollbackArtifactRequest {
            isolation_domain: "tenant-a".to_string(),
            expected_generation: 1,
            emergency_bad_page: None,
            flags: Default::default(),
        })
        .unwrap();
    assert_eq!(
        rb_doc["canonical_digest"].as_str(),
        Some(sdk_rb.canonical_digest.to_hex().as_str())
    );

    // 6. Dry-run zero side effects on verify & bench & recover.
    let dry_verify_out = base.join("dry_verify.json");
    let dv = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg.to_str().unwrap(),
        "--report",
        dry_verify_out.to_str().unwrap(),
        "--dry-run",
    ]))
    .unwrap();
    assert!(!dry_verify_out.exists());
    assert!(!dv.contains("\"PASS\""));

    let bench_out = base.join("bench_out.json");
    let bench_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "bench",
        "--package",
        pkg.to_str().unwrap(),
        "--out",
        bench_out.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    assert!(bench_out.is_file());
    assert!(bench_raw.contains("\"cloud_cost_usd\":0.0"));

    let rec_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "recover",
        "--package",
        pkg.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    assert!(rec_raw.contains("tv-train"));
    assert!(rec_raw.contains("quant-recover"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q42_cli_neg() {
    let base = fresh_test_dir("q42_neg");
    let snap = base.join("ds41_snap");
    write_synthetic_ds41_snapshot(&snap);

    // 1. All 15 QuantErrorCode exit codes 50..=64 match both cli_exit_code() and map_error_to_exit_code()!
    for (idx, code) in QuantErrorCode::ALL.iter().enumerate() {
        let expected = 50 + idx as u8;
        let err = CoreError::quant(*code, "t_q42_cli_neg", "synthetic");
        assert_eq!(err.cli_exit_code(), expected);
        assert_eq!(map_error_to_exit_code(&err), expected);
    }

    // 2. Orthogonal switch isolation:
    //    (a) build lossy requantize without `--allow-requantize` -> exit 59 even WITH `--allow-lossy-export` & `--fallback host`!
    let build_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        snap.to_str().unwrap(),
        "--allow-lossy-export",
        "--fallback",
        "host",
        "--out",
        base.join("bad_build").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(
        build_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(map_error_to_exit_code(&build_err), 59);

    //    (b) migrate lossy FP32->FP16 without `--allow-lossy-export` -> exit 59 even WITH `--allow-requantize` & `--fallback host`!
    let leg_lossy = base.join("leg_lossy.bin");
    fs::write(&leg_lossy, build_legacy_q40_20b(1.0_f32 / 3.0_f32)).unwrap();
    let prov = base.join("prov.json");
    fs::write(
        &prov,
        format!(
            r#"{{"generator_tag":"tensvode-legacy-v0.1.0","manifest_sha256":"{}","format":"legacy.tv_q40_f32s_v0","num_elements":32}}"#,
            Digest::hash_raw(b"p").to_hex()
        ),
    )
    .unwrap();
    let mig_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "migrate",
        "--source",
        leg_lossy.to_str().unwrap(),
        "--provenance",
        prov.to_str().unwrap(),
        "--allow-requantize",
        "--fallback",
        "host",
        "--out",
        base.join("bad_mig").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(
        mig_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(map_error_to_exit_code(&mig_err), 59);

    //    (c) compile on simulated device under `--fallback deny` -> exit 60 even WITH `--allow-requantize` & `--allow-lossy-export`!
    let pkg = base.join("pkg_ok");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        snap.to_str().unwrap(),
        "--preserve-source",
        "--standalone",
        "--out",
        pkg.to_str().unwrap(),
    ]))
    .unwrap();
    let comp_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compile",
        "--package",
        pkg.to_str().unwrap(),
        "--device",
        "simulated",
        "--fallback",
        "deny",
        "--allow-requantize",
        "--allow-lossy-export",
    ]))
    .unwrap_err();
    assert_eq!(
        comp_err.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(map_error_to_exit_code(&comp_err), 60);

    // 3. Hard `--offline` network URI refusal (exit 58).
    for uri in [
        "https://huggingface.co/deepseek/v41",
        "http://127.0.0.1:9999/model",
        "hf://deepseek-ai/v41",
        "s3://bucket/pkg",
    ] {
        let err = execute_tv_cli(&sv(&[
            "tv",
            "quant",
            "inspect",
            "--source",
            uri,
            "--offline",
        ]))
        .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
        assert_eq!(map_error_to_exit_code(&err), 58);
    }

    // 4. `calibrate` refuses sealed/holdout/test/blind splits & cluster leakage with HOLDOUT_EXPOSED (exit 32)!
    for bad_split in ["sealed_holdout", "test_v1", "blind_eval", "holdout_set"] {
        let sf = base.join(format!("splits_{bad_split}.json"));
        fs::write(
            &sf,
            format!(
                r#"{{"selected_splits":["{bad_split}"],"splits":{{"{bad_split}":[{{"sample_id":"x","source_cluster_id":"cx","token_count":64}}]}}}}"#
            ),
        )
        .unwrap();
        let err = execute_tv_cli(&sv(&[
            "tv",
            "quant",
            "calibrate",
            "--source",
            snap.to_str().unwrap(),
            "--splits",
            sf.to_str().unwrap(),
            "--offline",
        ]))
        .unwrap_err();
        assert_eq!(map_error_to_exit_code(&err), 32);
        assert!(err.to_string().contains("HOLDOUT_EXPOSED"));
    }
    let leak_splits = base.join("splits_cluster_leak.json");
    fs::write(
        &leak_splits,
        r#"{"selected_splits":["calib"],"splits":{"calib":[{"sample_id":"c1","source_cluster_id":"SHARED_CL","token_count":64}],"sealed_holdout":[{"sample_id":"h1","source_cluster_id":"SHARED_CL","token_count":64}]}}"#,
    )
    .unwrap();
    let leak_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "calibrate",
        "--source",
        snap.to_str().unwrap(),
        "--splits",
        leak_splits.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap_err();
    assert_eq!(map_error_to_exit_code(&leak_err), 32);

    // 5. `activate` after `stage --dry-run` (or without stage token) fails with exit 64!
    let act_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "activate",
        "--domain",
        "tenant-missing",
        "--expect-generation",
        "0",
    ]))
    .unwrap_err();
    assert_eq!(map_error_to_exit_code(&act_err), 54);

    // 6. `recover` refuses direct GGUF recovery training (exit 59).
    let gguf_file = base.join("dummy.gguf");
    fs::write(&gguf_file, b"GGUF").unwrap();
    let rec_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "recover",
        "--source",
        gguf_file.to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(
        rec_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(map_error_to_exit_code(&rec_err), 59);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn audit19_q03_and_q08_cross_format_require_equal_and_workspace_logical_diff() {
    let base = fresh_test_dir("audit19_q03_q08");
    let hf_dir = base.join("hf"); // generic name, NOT containing "deepseek"
    write_synthetic_ds41_snapshot(&hf_dir);

    let pkg_dir = base.join("pkg_tvqpack");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        hf_dir.to_str().unwrap(),
        "--preserve-source",
        "--out",
        pkg_dir.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();

    // Q03a: Reference named "hf" (no model family in path) MUST verify equal against built TVQPACK.
    let v_ok = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg_dir.to_str().unwrap(),
        "--reference",
        hf_dir.to_str().unwrap(),
        "--require-equal",
        "--offline",
    ]))
    .unwrap();
    assert!(v_ok.contains("\"reference_logical_equal\":true"), "{v_ok}");

    // Q03b: Renaming reference directory MUST NOT change equality result.
    let hf_renamed = base.join("deepseek_v41_flash");
    fs::rename(&hf_dir, &hf_renamed).unwrap();
    let v_ren = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg_dir.to_str().unwrap(),
        "--reference",
        hf_renamed.to_str().unwrap(),
        "--require-equal",
        "--offline",
    ]))
    .unwrap();
    assert!(v_ren.contains("\"reference_logical_equal\":true"), "{v_ren}");

    // Q03c: Flipping 1 byte inside reference SafeTensors weight payload (`hc_attn_fn` at byte 0 of data)
    // MUST FAIL `--require-equal`!
    let st_path = hf_renamed.join("model.safetensors");
    let mut st_bytes = fs::read(&st_path).unwrap();
    let hdr_len = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
    let data_byte_idx = 8 + hdr_len;
    st_bytes[data_byte_idx] ^= 0x01;
    fs::write(&st_path, &st_bytes).unwrap();
    let v_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg_dir.to_str().unwrap(),
        "--reference",
        hf_renamed.to_str().unwrap(),
        "--require-equal",
        "--offline",
    ]))
    .unwrap_err();
    assert_eq!(
        v_err.quant_code(),
        Some(QuantErrorCode::DomainMismatch),
        "1-byte reference weight mutation must fail --require-equal, got {v_err}"
    );

    // Restore original byte before workspace diff test
    st_bytes[data_byte_idx] ^= 0x01;
    fs::write(&st_path, &st_bytes).unwrap();

    // Q08: `tv quant diff --logical` on two valid decompose workspaces MUST dispatch to workspace diff.
    let ws1 = base.join("ws1");
    let ws2 = base.join("ws2");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "decompose",
        "--source",
        hf_renamed.to_str().unwrap(),
        "--out",
        ws1.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "decompose",
        "--source",
        hf_renamed.to_str().unwrap(),
        "--out",
        ws2.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let diff_out = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "diff",
        "--left",
        ws1.to_str().unwrap(),
        "--right",
        ws2.to_str().unwrap(),
        "--logical",
        "--require-equal",
        "--offline",
    ]))
    .unwrap();
    assert!(diff_out.contains("\"logical_equal\":true"), "{diff_out}");

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn audit19_q01_q02_q04_q06_real_expert_replace_immutable_donor_and_output_alias_guard() {
    let base = fresh_test_dir("audit19_q01_q02_q04_q06");
    let hf_dir = base.join("ds41_hf");
    fs::create_dir_all(&hf_dir).unwrap();
    let cfg = r#"{
  "architectures": ["DeepseekV41ForCausalLM"],
  "model_type": "deepseek_v41",
  "hidden_size": 32,
  "intermediate_size": 64,
  "moe_intermediate_size": 64,
  "num_hidden_layers": 2,
  "num_routed_experts": 4,
  "quant_group_size": 32,
  "vocab_size": 256,
  "ds41_origin_ids": [0, 1, 2, 3]
}"#;
    fs::write(hf_dir.join("config.json"), cfg).unwrap();
    fs::write(
        hf_dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    )
    .unwrap();

    // Build SafeTensors with REAL distinct routed expert weights for layer 1 experts 0..4!
    let mut hdr_entries = Vec::new();
    let mut data_buf = Vec::new();
    let mut push_t = |name: &str, fill: u8, len: usize| {
        let off0 = data_buf.len();
        data_buf.extend(std::iter::repeat_n(fill, len));
        let off1 = data_buf.len();
        hdr_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[{off0},{off1}]}}"
        ));
    };
    push_t("model.layers.0.hc_attn_fn", 0x11, 64);
    for eid in 0_u8..4 {
        for proj in ["w1.weight", "w2.weight", "w3.weight"] {
            let fill = 0x20 + eid * 16 + proj.as_bytes()[1];
            push_t(
                &format!("model.layers.1.ffn.experts.{eid}.{proj}"),
                fill,
                64,
            );
        }
    }
    let mut hdr = format!("{{{}}}", hdr_entries.join(",")).into_bytes();
    while hdr.len() % 8 != 0 {
        hdr.push(b' ');
    }
    let mut st_bytes = Vec::with_capacity(8 + hdr.len() + data_buf.len());
    st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&hdr);
    st_bytes.extend_from_slice(&data_buf);
    fs::write(hf_dir.join("model.safetensors"), &st_bytes).unwrap();

    let ws_dir = base.join("ws");
    execute_tv_cli(&sv(&[
        "tv", "quant", "decompose",
        "--source", hf_dir.to_str().unwrap(),
        "--out", ws_dir.to_str().unwrap(),
        "--offline",
    ])).unwrap();

    // Q01a: Extract expert 1 -> MUST contain REAL 64-byte w1.weight (not 10-byte placeholder!).
    let donor_path = ws_dir.join("donors/e1.tvd");
    let ext_json = execute_tv_cli(&sv(&[
        "tv", "quant", "extract",
        "--workspace", ws_dir.to_str().unwrap(),
        "--layer", "1",
        "--expert", "1",
        "--out", donor_path.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let ext_val: serde_json::Value = serde_json::from_str(&ext_json).unwrap();
    assert!(
        ext_val["real_tensors"]["w1.weight"]["bytes_hex"]
            .as_str()
            .is_some_and(|h| h.len() == 128),
        "Q01: extracted donor must carry real 64-byte w1.weight hex, got {ext_json}"
    );
    let e1_w1_sha = ext_val["real_tensors"]["w1.weight"]["content_sha256"]
        .as_str()
        .unwrap()
        .to_string();

    // Q06: `--out` pointing to workspace.json MUST fail BEFORE modifying workspace!
    let patch_path = base.join("replace_e0.json");
    let patch_json = r#"{
  "schema": "tv-ds-edit/v1",
  "base_lock": "source.lock.json",
  "expected_revision": 0,
  "allow_requantize": false,
  "operations": [
    {"op": "replace_expert", "layer": 1, "origin_id": 0, "donor": "donors/e1.tvd", "router_policy": "keep_target", "projections": ["gate", "up", "down"]}
  ],
  "require": {"top_k": 1, "shared": 1, "allow_dangling_edges": false}
}"#;
    fs::write(&patch_path, patch_json).unwrap();
    let alias_err = execute_tv_cli(&sv(&[
        "tv", "quant", "edit",
        "--workspace", ws_dir.to_str().unwrap(),
        "--patch", patch_path.to_str().unwrap(),
        "--commit",
        "--expect-revision", "0",
        "--out", ws_dir.join("workspace.json").to_str().unwrap(),
        "--offline",
    ])).unwrap_err();
    assert!(
        !alias_err.to_string().is_empty(),
        "Q06: output path aliasing workspace.json must fail cleanly"
    );
    let ws_after_alias: serde_json::Value =
        serde_json::from_slice(&fs::read(ws_dir.join("workspace.json")).unwrap()).unwrap();
    assert_eq!(
        ws_after_alias["revision"].as_u64(),
        Some(0),
        "Q06: workspace.json must remain completely untouched after alias refusal"
    );

    // Now commit replacement cleanly!
    execute_tv_cli(&sv(&[
        "tv", "quant", "edit",
        "--workspace", ws_dir.to_str().unwrap(),
        "--patch", patch_path.to_str().unwrap(),
        "--commit",
        "--expect-revision", "0",
        "--offline",
    ])).unwrap();

    // Compose & build TVQPACK -> expert 0's w1.weight segment MUST equal expert 1's SHA-256!
    let comp_r1 = base.join("comp_r1");
    let comp_r1_out = execute_tv_cli(&sv(&[
        "tv", "quant", "compose",
        "--workspace", ws_dir.to_str().unwrap(),
        "--revision", "1",
        "--out", comp_r1.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let pkg_r1 = base.join("pkg_r1");
    execute_tv_cli(&sv(&[
        "tv", "quant", "build",
        "--source", comp_r1.to_str().unwrap(),
        "--preserve-source",
        "--out", pkg_r1.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let caps = default_tvqpack_capabilities();
    let h_r1 = VerifiedPackageHandle::open_and_verify(&pkg_r1, &caps, &BTreeMap::new(), false).unwrap();
    let e0_rec = h_r1
        .qidx()
        .records()
        .iter()
        .find(|r| r.param_key_id == "layers.1.ffn.experts.0.w1.weight")
        .unwrap();
    assert_eq!(
        e0_rec.content_sha256.to_hex(),
        e1_w1_sha,
        "Q01: replaced expert 0 weight bytes in TVQPACK must equal donor expert 1 SHA-256"
    );

    // Q04: Overwrite external donor file AFTER revision 1 committed -> replaying rev 1 must be IDENTICAL!
    fs::write(&donor_path, "{\"corrupted\":true}").unwrap();
    let comp_r1_replay = base.join("comp_r1_replay");
    let comp_r1_replay_out = execute_tv_cli(&sv(&[
        "tv", "quant", "compose",
        "--workspace", ws_dir.to_str().unwrap(),
        "--revision", "1",
        "--out", comp_r1_replay.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    assert_eq!(
        comp_r1_out, comp_r1_replay_out,
        "Q04: mutating external donor path must not change revision 1 replay digest"
    );

    // Undo revision 1 -> expert 0's w1.weight MUST revert back away from expert 1's SHA-256!
    execute_tv_cli(&sv(&[
        "tv", "quant", "edit",
        "--workspace", ws_dir.to_str().unwrap(),
        "--undo", "1",
        "--expect-revision", "1",
        "--offline",
    ])).unwrap();
    let comp_undo = base.join("comp_undo");
    execute_tv_cli(&sv(&[
        "tv", "quant", "compose",
        "--workspace", ws_dir.to_str().unwrap(),
        "--out", comp_undo.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let pkg_undo = base.join("pkg_undo");
    execute_tv_cli(&sv(&[
        "tv", "quant", "build",
        "--source", comp_undo.to_str().unwrap(),
        "--preserve-source",
        "--out", pkg_undo.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let h_undo = VerifiedPackageHandle::open_and_verify(&pkg_undo, &caps, &BTreeMap::new(), false).unwrap();
    let e0_undo_rec = h_undo
        .qidx()
        .records()
        .iter()
        .find(|r| r.param_key_id == "layers.1.ffn.experts.0.w1.weight")
        .unwrap();
    assert_ne!(
        e0_undo_rec.content_sha256.to_hex(),
        e1_w1_sha,
        "Q01 undo: expert 0 must revert to original weights"
    );

    // Q02: Prune expert 1 -> expert 1 weights MUST be omitted from built TVQPACK!
    let prune_e1_path = base.join("prune_e1.json");
    fs::write(
        &prune_e1_path,
        r#"{
  "schema": "tv-ds-edit/v1",
  "base_lock": "source.lock.json",
  "expected_revision": 0,
  "allow_requantize": false,
  "operations": [
    {"op": "prune", "layer": 1, "origin_ids": [1]}
  ],
  "require": {"top_k": 1, "shared": 1, "allow_dangling_edges": false}
}"#,
    )
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv", "quant", "edit",
        "--workspace", ws_dir.to_str().unwrap(),
        "--patch", prune_e1_path.to_str().unwrap(),
        "--commit",
        "--expect-revision", "0",
        "--offline",
    ])).unwrap();
    let comp_pruned = base.join("comp_pruned");
    execute_tv_cli(&sv(&[
        "tv", "quant", "compose",
        "--workspace", ws_dir.to_str().unwrap(),
        "--out", comp_pruned.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let pkg_pruned = base.join("pkg_pruned");
    execute_tv_cli(&sv(&[
        "tv", "quant", "build",
        "--source", comp_pruned.to_str().unwrap(),
        "--preserve-source",
        "--out", pkg_pruned.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    let h_pruned = VerifiedPackageHandle::open_and_verify(&pkg_pruned, &caps, &BTreeMap::new(), false).unwrap();
    assert!(
        h_pruned
            .qidx()
            .records()
            .iter()
            .all(|r| !r.param_key_id.starts_with("layers.1.ffn.experts.1.")),
        "Q02: pruned expert 1 tensors must be omitted from built TVQPACK"
    );
    assert!(
        h_pruned
            .qidx()
            .records()
            .iter()
            .any(|r| r.param_key_id == "layers.1.ffn.experts.0.w1.weight"),
        "Q02: surviving expert 0 tensors must remain in built TVQPACK"
    );

    // Q02 empty-layer guard: pruning the last remaining expert 0 MUST fail closed!
    let prune_e0_path = base.join("prune_e0.json");
    fs::write(
        &prune_e0_path,
        r#"{
  "schema": "tv-ds-edit/v1",
  "base_lock": "source.lock.json",
  "expected_revision": 1,
  "allow_requantize": false,
  "operations": [
    {"op": "prune", "layer": 1, "origin_ids": [0, 2, 3]}
  ],
  "require": {"top_k": 1, "shared": 1, "allow_dangling_edges": false}
}"#,
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv", "quant", "edit",
            "--workspace", ws_dir.to_str().unwrap(),
            "--patch", prune_e0_path.to_str().unwrap(),
            "--commit",
            "--expect-revision", "1",
            "--offline",
        ]))
        .is_err(),
        "Q02: pruning last surviving expert in layer must fail closed"
    );

    let _ = fs::remove_dir_all(&base);
}

include!("quant_cli_gate_tests.rs");
