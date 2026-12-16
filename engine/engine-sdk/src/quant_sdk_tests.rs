#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::SigningKey;
use tensvode_core_error::{CoreError, QuantErrorCode};
use tensvode_quant_ir::Digest;

use super::*;
use crate::quant_sdk_verify::{
    ENGRAM_PAGES_CAPABILITY, ENGRAM_ROW_BYTES, MANIFEST_REL_PATH, MERKLE_LEAF_4M_BYTES, MRKL_MAGIC,
    PMRK_MAGIC, QIDX_HEADER_BYTES, QIDX_MAGIC, QIDX_REL_PATH, TVQPACK_MAGIC, TVQPACK_MAJOR_VERSION,
    TvqEngramPageTableRef, TvqManifestDoc, TvqParentDependency, TvqShardRecord,
    compute_merkle_root, engram_small_page_internal_hash, engram_small_page_leaf_hash,
    merkle_4m_internal_hash, merkle_4m_leaf_hash,
};

#[allow(clippy::too_many_arguments)]
fn build_test_tvqpack_files(
    dir: &Path,
    model_family: &str,
    source_model_rev: &str,
    graph_ref: Digest,
    binding_id: Digest,
    required_capabilities: Vec<String>,
    shard_payload: &[u8],
    engram_rows: Option<(u32, u64, u64, Vec<u8>)>,
    parent_dependency: Option<TvqParentDependency>,
    signing: Option<(&str, &ed25519_dalek::SigningKey)>,
) -> CoreResult<Digest> {
    use ed25519_dalek::Signer;
    fs::create_dir_all(dir.join("weights"))
        .map_err(|e| CoreError::IoError(format!("mkdir weights: {e}")))?;
    fs::create_dir_all(dir.join("tables"))
        .map_err(|e| CoreError::IoError(format!("mkdir tables: {e}")))?;
    fs::create_dir_all(dir.join("index"))
        .map_err(|e| CoreError::IoError(format!("mkdir index: {e}")))?;
    fs::create_dir_all(dir.join("integrity"))
        .map_err(|e| CoreError::IoError(format!("mkdir integrity: {e}")))?;

    let align = 64_usize;
    let aligned_len = shard_payload.len().max(align).div_ceil(align) * align;
    let mut padded = vec![0_u8; aligned_len];
    padded[..shard_payload.len()].copy_from_slice(shard_payload);
    let shard0_rel = "weights/shard_0000_a64.tvq".to_string();
    fs::write(dir.join(&shard0_rel), &padded)
        .map_err(|e| CoreError::IoError(format!("write shard0: {e}")))?;

    let mut leaves0 = Vec::new();
    for (idx, chunk) in padded.chunks(MERKLE_LEAF_4M_BYTES).enumerate() {
        leaves0.push(merkle_4m_leaf_hash(0, idx as u64, chunk));
    }
    let root0 = compute_merkle_root(leaves0.clone(), merkle_4m_internal_hash)?;
    let mut mrkl0 = Vec::with_capacity(32 + leaves0.len() * 32);
    mrkl0.extend_from_slice(MRKL_MAGIC);
    mrkl0.extend_from_slice(&0_u64.to_le_bytes());
    mrkl0.extend_from_slice(&(padded.len() as u64).to_le_bytes());
    mrkl0.extend_from_slice(&(leaves0.len() as u64).to_le_bytes());
    for l in &leaves0 {
        mrkl0.extend_from_slice(l.as_bytes());
    }
    fs::write(dir.join("integrity/shard_0000.mrkl"), &mrkl0)
        .map_err(|e| CoreError::IoError(format!("write mrkl0: {e}")))?;

    let mut shards = vec![TvqShardRecord {
        shard_id: 0,
        relative_path: shard0_rel,
        byte_len: padded.len() as u64,
        merkle_root_4m: root0,
        alignment: align as u64,
    }];
    let mut req_caps = required_capabilities;
    let mut engram_tables = Vec::new();

    if let Some((layer_id, row_count, page_bytes, raw_rows)) = engram_rows {
        let rows_per_page = page_bytes / ENGRAM_ROW_BYTES;
        let page_count = row_count.div_ceil(rows_per_page);
        let total_bytes = (page_count * page_bytes) as usize;
        let mut shard_buf = vec![0_u8; total_bytes];
        let mut sp_leaves = Vec::with_capacity(page_count as usize);
        for p in 0..page_count {
            let start_row = p * rows_per_page;
            let valid_rows = row_count.saturating_sub(start_row).min(rows_per_page);
            let p_off = (p * page_bytes) as usize;
            let src_start = (start_row * ENGRAM_ROW_BYTES) as usize;
            let copy_len = (valid_rows * ENGRAM_ROW_BYTES) as usize;
            if src_start + copy_len <= raw_rows.len() {
                shard_buf[p_off..p_off + copy_len]
                    .copy_from_slice(&raw_rows[src_start..src_start + copy_len]);
            }
            sp_leaves.push(engram_small_page_leaf_hash(
                1,
                u64::from(layer_id),
                p,
                valid_rows,
                &shard_buf[p_off..p_off + (page_bytes as usize)],
            ));
        }
        let sp_root = compute_merkle_root(sp_leaves.clone(), engram_small_page_internal_hash)?;
        let rel = format!("tables/engram_l{layer_id}_p{page_bytes}.tvq");
        fs::write(dir.join(&rel), &shard_buf)
            .map_err(|e| CoreError::IoError(format!("write engram shard: {e}")))?;

        let mut leaves1 = Vec::new();
        for (idx, chunk) in shard_buf.chunks(MERKLE_LEAF_4M_BYTES).enumerate() {
            leaves1.push(merkle_4m_leaf_hash(1, idx as u64, chunk));
        }
        let root1 = compute_merkle_root(leaves1.clone(), merkle_4m_internal_hash)?;
        let mut mrkl1 = Vec::with_capacity(32 + leaves1.len() * 32);
        mrkl1.extend_from_slice(MRKL_MAGIC);
        mrkl1.extend_from_slice(&1_u64.to_le_bytes());
        mrkl1.extend_from_slice(&(shard_buf.len() as u64).to_le_bytes());
        mrkl1.extend_from_slice(&(leaves1.len() as u64).to_le_bytes());
        for l in &leaves1 {
            mrkl1.extend_from_slice(l.as_bytes());
        }
        fs::write(dir.join("integrity/shard_0001.mrkl"), &mrkl1)
            .map_err(|e| CoreError::IoError(format!("write mrkl1: {e}")))?;

        let mut pmrk = Vec::with_capacity(48 + sp_leaves.len() * 32);
        pmrk.extend_from_slice(PMRK_MAGIC);
        pmrk.extend_from_slice(&1_u64.to_le_bytes());
        pmrk.extend_from_slice(&layer_id.to_le_bytes());
        pmrk.extend_from_slice(&0_u32.to_le_bytes());
        pmrk.extend_from_slice(&row_count.to_le_bytes());
        pmrk.extend_from_slice(&page_bytes.to_le_bytes());
        pmrk.extend_from_slice(&page_count.to_le_bytes());
        for l in &sp_leaves {
            pmrk.extend_from_slice(l.as_bytes());
        }
        fs::write(
            dir.join(format!("integrity/engram_l{layer_id}.pmrk")),
            &pmrk,
        )
        .map_err(|e| CoreError::IoError(format!("write pmrk: {e}")))?;

        shards.push(TvqShardRecord {
            shard_id: 1,
            relative_path: rel.clone(),
            byte_len: shard_buf.len() as u64,
            merkle_root_4m: root1,
            alignment: page_bytes,
        });
        engram_tables.push(TvqEngramPageTableRef {
            layer_id,
            shard_id: 1,
            relative_path: rel,
            row_count,
            row_bytes: ENGRAM_ROW_BYTES,
            page_bytes,
            rows_per_page,
            page_count,
            small_page_root: sp_root,
            shard_root_4m: root1,
        });
        if !req_caps.iter().any(|c| c == ENGRAM_PAGES_CAPABILITY) {
            req_caps.push(ENGRAM_PAGES_CAPABILITY.to_string());
        }
    }

    let param_name = "layers.0.mlp.w_gate";
    let variant_id = Digest::hash_domain("test_variant", shard_payload);
    let content_sha = Digest::hash_raw(shard_payload);
    let mut leaf_page = Vec::new();
    leaf_page.push(0x01_u8);
    leaf_page.push(0_u8);
    leaf_page.extend_from_slice(&1_u32.to_le_bytes());
    leaf_page.extend_from_slice(&(param_name.len() as u32).to_le_bytes());
    leaf_page.extend_from_slice(param_name.as_bytes());
    leaf_page.extend_from_slice(variant_id.as_bytes());
    leaf_page.push(0_u8);
    leaf_page.push(0_u8);
    leaf_page.extend_from_slice(&0_u32.to_le_bytes());
    leaf_page.extend_from_slice(&0_u64.to_le_bytes());
    leaf_page.extend_from_slice(&0_u64.to_le_bytes());
    leaf_page.extend_from_slice(&(shard_payload.len() as u64).to_le_bytes());
    leaf_page.extend_from_slice(&(padded.len() as u64).to_le_bytes());
    leaf_page.extend_from_slice(content_sha.as_bytes());

    let qidx_root = Digest::hash_raw(&leaf_page);
    let mut qidx_buf = vec![0_u8; QIDX_HEADER_BYTES];
    qidx_buf[0..8].copy_from_slice(QIDX_MAGIC);
    qidx_buf[8] = 1;
    qidx_buf[12..16].copy_from_slice(&1_u32.to_le_bytes());
    qidx_buf[16..24].copy_from_slice(&1_u64.to_le_bytes());
    qidx_buf[24..32].copy_from_slice(&(QIDX_HEADER_BYTES as u64).to_le_bytes());
    qidx_buf[32..36].copy_from_slice(&(leaf_page.len() as u32).to_le_bytes());
    qidx_buf[40..72].copy_from_slice(qidx_root.as_bytes());
    qidx_buf.extend_from_slice(&leaf_page);
    fs::write(dir.join(QIDX_REL_PATH), &qidx_buf)
        .map_err(|e| CoreError::IoError(format!("write qidx: {e}")))?;

    let mut manifest = TvqManifestDoc {
        magic: TVQPACK_MAGIC.to_string(),
        major: TVQPACK_MAJOR_VERSION,
        minor: 0,
        model_family: model_family.to_string(),
        source_model_rev: source_model_rev.to_string(),
        graph_ref,
        binding_id,
        required_capabilities: req_caps,
        excluded_branches: Vec::new(),
        index_root_sha256: qidx_root,
        shards,
        engram_page_tables: engram_tables,
        parent_dependency,
        signature_key_id: None,
        signature_ed25519_hex: None,
    };

    if let Some((key_id, sk)) = signing {
        manifest.signature_key_id = Some(key_id.to_string());
        let payload = manifest.canonical_unsigned_payload();
        let sig = sk.sign(&payload);
        let mut hex = String::with_capacity(128);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &b in sig.to_bytes().iter() {
            hex.push(HEX[usize::from(b >> 4)] as char);
            hex.push(HEX[usize::from(b & 0x0f)] as char);
        }
        manifest.signature_ed25519_hex = Some(hex);
    }

    let json = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| CoreError::IoError(format!("serialize manifest: {e}")))?;
    fs::write(dir.join(MANIFEST_REL_PATH), &json)
        .map_err(|e| CoreError::IoError(format!("write manifest: {e}")))?;
    Ok(manifest.root_digest())
}

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_test_dir(tag: &str) -> PathBuf {
    let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tensvode_quant_sdk_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_signing_key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn metal_m4_profile() -> DeviceTargetProfile {
    DeviceTargetProfile {
        device_fingerprint: "apple-m4-max-40gpu-128g".to_string(),
        provider: "metal".to_string(),
        arch_tag: "apple_m4_max".to_string(),
        driver_version: "metal-4.0".to_string(),
        alignment_bytes: 16384,
        native_fused_formats: vec![
            "tv.ds_ih4_swar_v1".to_string(),
            "tv.ds_mxfp4_v1".to_string(),
            "tv.sym_int4_v1".to_string(),
        ],
        device_tile_formats: vec!["ggml.q4_k_v1".to_string()],
        is_simulated: false,
    }
}

fn cuda_h200_profile() -> DeviceTargetProfile {
    DeviceTargetProfile {
        device_fingerprint: "nvidia-h200-sxm-141g".to_string(),
        provider: "cuda".to_string(),
        arch_tag: "sm_90a".to_string(),
        driver_version: "cuda-12.8".to_string(),
        alignment_bytes: 4096,
        native_fused_formats: vec![
            "tv.ds_ih4_swar_v1".to_string(),
            "tv.nvfp4.g16_e4m3_global_v1".to_string(),
        ],
        device_tile_formats: vec!["tv.sym_int4_v1".to_string()],
        is_simulated: false,
    }
}

fn assert_quant_err(err: CoreError, expected: QuantErrorCode) {
    match err {
        CoreError::Quant(diag) => {
            assert_eq!(
                diag.code,
                expected,
                "expected {:?} (exit {}), got {:?} (exit {}): {}",
                expected,
                expected.exit_code(),
                diag.code,
                diag.code.exit_code(),
                diag.detail
            );
        }
        other => panic!("expected CoreError::Quant({expected:?}), got {other:?}"),
    }
}

#[test]
fn t_q42_sdk_pos() {
    let base = unique_test_dir("q42_pos");
    let pkg_a = base.join("pkg_a");
    let pkg_b = base.join("pkg_b");
    let out_a = base.join("imported_a");
    let out_b = base.join("imported_b");

    let sk = test_signing_key(0x42);
    let pk = sk.verifying_key().to_bytes();

    let graph_ref = Digest::hash_domain("test_graph", b"deepseek-v4.1-flash");
    let binding_a = Digest::hash_domain("test_binding", b"binding-a");
    let binding_b = Digest::hash_domain("test_binding", b"binding-b");

    let root_a = build_test_tvqpack_files(
        &pkg_a,
        "deepseek-v4.1-flash",
        "rev-2026-12-16-a",
        graph_ref,
        binding_a,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"quantized-weight-payload-alpha-0123456789abcdef",
        None,
        None,
        Some(("pkg-release-k1", &sk)),
    )
    .unwrap();
    let root_b = build_test_tvqpack_files(
        &pkg_b,
        "deepseek-v4.1-flash",
        "rev-2026-12-16-b",
        graph_ref,
        binding_b,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"quantized-weight-payload-beta-fedcba9876543210-extra",
        None,
        None,
        None, // Unsigned: exercises engine-builder inspect_artifact_strict / bind_artifact_strict cross-check!
    )
    .unwrap();

    let sdk = QuantSdkService::new();
    sdk.register_trusted_package_pubkey("pkg-release-k1", pk)
        .unwrap();

    // 1. Inspect signed & unsigned packages and verify canonical digest CLI parity (no host paths!).
    let insp_a = sdk.inspect_package(&pkg_a).unwrap();
    assert_eq!(insp_a.root_digest, root_a);
    assert!(insp_a.signed);
    assert_eq!(insp_a.signature_key_id.as_deref(), Some("pkg-release-k1"));
    assert_eq!(insp_a.readiness, "Executable");
    let expected_cli_digest = canonical_cli_parity_digest(
        "quant_inspect",
        &[
            ("binding_id", &binding_a.to_hex()),
            ("format", "tvqpack"),
            ("graph_ref", &graph_ref.to_hex()),
            ("index_root", &insp_a.index_root_sha256.to_hex()),
            ("model_family", "deepseek-v4.1-flash"),
            ("readiness", "Executable"),
            ("root_digest", &root_a.to_hex()),
        ],
    );
    assert_eq!(insp_a.canonical_digest, expected_cli_digest);
    let insp_json = insp_a.to_canonical_json().unwrap();
    assert!(!insp_json.contains(&base.to_string_lossy().to_string()));

    let insp_b = sdk.inspect_package(&pkg_b).unwrap();
    assert_eq!(insp_b.root_digest, root_b);
    assert!(!insp_b.signed);

    // 2. Diff packages (self-diff identical, A vs B detects binding & shard change).
    let diff_same = sdk.diff_packages(&pkg_a, &pkg_a).unwrap();
    assert!(diff_same.identical);
    assert!(diff_same.modified_shards.is_empty());
    let diff_ab = sdk.diff_packages(&pkg_a, &pkg_b).unwrap();
    assert!(!diff_ab.identical);
    assert!(diff_ab.binding_changed);
    assert_eq!(diff_ab.modified_shards, vec!["weights/shard_0000_a64.tvq"]);

    // 3. Import A & B and compile for Metal M4 Max.
    let rec_a = sdk
        .import_package(&pkg_a, ImportMode::Copy, &out_a, true)
        .unwrap();
    let rec_b = sdk
        .import_package(&pkg_b, ImportMode::Copy, &out_b, true)
        .unwrap();
    let metal = metal_m4_profile();
    let plan_a = sdk
        .compile_for_device(&rec_a.artifact_id, &metal, FallbackPolicy::Deny)
        .unwrap();
    assert_eq!(plan_a.selected_tier, CompiledExecutionTier::Fused);
    sdk.verify_plan_for_device(&plan_a, &metal).unwrap();
    let plan_b = sdk
        .compile_for_device(&rec_b.artifact_id, &metal, FallbackPolicy::Deny)
        .unwrap();
    assert_ne!(plan_a.plan_id, plan_b.plan_id);

    // 4. Lifecycle: dry_run stage has zero side effects and emits NO activatable token;
    //    real stage -> activate -> rollback -> bad-page emergency rollback all work cleanly!
    let mgr = sdk
        .init_hotswap_domain(
            "tenant-alpha",
            &rec_a.artifact_id,
            plan_a.plan_id,
            BadPageCircuitBreakerConfig {
                max_bad_pages_before_trip: 1,
            },
        )
        .unwrap();
    assert_eq!(mgr.current_generation(), 0);

    let dry_stage = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-alpha".to_string(),
            artifact_id: rec_b.artifact_id.clone(),
            compiled_plan: plan_b.clone(),
            current_device: metal.clone(),
            active_bytes: 1_000_000,
            staged_bytes: 1_000_000,
            shared_bytes: 200_000,
            scratch_bytes: 100_000,
            reserve_bytes: 100_000,
            ceiling_bytes: 4_000_000,
            warmup_probe_ok: true,
            requires_requantize: false,
            requires_lossy_export: false,
            flags: QuantSdkFlags {
                dry_run: true,
                ..QuantSdkFlags::default()
            },
        })
        .unwrap();
    assert!(dry_stage.dry_run);
    assert!(!dry_stage.activatable);
    assert!(dry_stage.stage_token.is_none());
    assert!(mgr.status().unwrap().staged_token_id.is_none());

    let live_stage = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-alpha".to_string(),
            artifact_id: rec_b.artifact_id.clone(),
            compiled_plan: plan_b.clone(),
            current_device: metal.clone(),
            active_bytes: 1_000_000,
            staged_bytes: 1_000_000,
            shared_bytes: 200_000,
            scratch_bytes: 100_000,
            reserve_bytes: 100_000,
            ceiling_bytes: 4_000_000,
            warmup_probe_ok: true,
            requires_requantize: false,
            requires_lossy_export: false,
            flags: QuantSdkFlags::default(),
        })
        .unwrap();
    assert!(live_stage.activatable);
    assert!(live_stage.stage_token.is_some());

    let act = sdk
        .activate_artifact(&ActivateArtifactRequest {
            isolation_domain: "tenant-alpha".to_string(),
            expected_generation: 0,
            stage_token: live_stage.stage_token,
            flags: QuantSdkFlags::default(),
        })
        .unwrap();
    assert!(act.committed);
    assert_eq!(act.active_generation, 1);

    let rb = sdk
        .rollback_artifact(&RollbackArtifactRequest {
            isolation_domain: "tenant-alpha".to_string(),
            expected_generation: 1,
            emergency_bad_page: Some((7, "crc_bad_page".to_string())),
            flags: QuantSdkFlags::default(),
        })
        .unwrap();
    assert!(rb.committed);
    assert_eq!(rb.active_generation, 2);
    assert!(rb.circuit_breaker.as_ref().unwrap().tripped);

    // 5. OpenPRX cross-repo routing by published alias + binding_id succeeds cleanly.
    sdk.publish_prx_alias(
        "tenant-alpha",
        "ds41-prod",
        &rec_a.artifact_id,
        plan_a.plan_id,
    )
    .unwrap();
    let decision = sdk
        .resolve_prx_route(&PrxQuantRouteRequest {
            isolation_domain: "tenant-alpha".to_string(),
            published_alias: "ds41-prod".to_string(),
            binding_id: binding_a,
            raw_kernel_override: None,
            bypass_budget_gate: false,
            force_lossy_bypass: false,
        })
        .unwrap();
    assert_eq!(decision.artifact_id, rec_a.artifact_id);
    assert_eq!(decision.plan_id, plan_a.plan_id);
    assert_eq!(decision.binding_id, binding_a);

    // 6. Verify DS41 editor workspace & prompt helpers exposed via QuantSdkService.
    let ws = QuantSdkService::open_ds41_fixture_workspace(2, &[0, 1, 2, 3], 64, 32, 32);
    assert_eq!(ws.revision(), 0);
    let specials = ds41_prompt::Ds41SpecialTokenIds::default();
    let tok = ds41_prompt::Ds41ByteFallbackTokenizer::new(specials);
    let encoded = QuantSdkService::encode_ds41_prompt(
        &[ds41_prompt::Ds41Message::User(vec![
            ds41_prompt::Ds41UserPart::Text("hello ds41".to_string()),
        ])],
        ds41_prompt::Ds41PromptMode::Chat,
        &tok,
    )
    .unwrap();
    assert!(!encoded.token_ids.is_empty());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q42_sdk_neg() {
    let base = unique_test_dir("q42_neg");
    let pkg_dir = base.join("pkg_tile");
    let out_dir = base.join("imported_tile");

    let graph_ref = Digest::hash_domain("test_graph", b"qwen4-tile");
    let binding_id = Digest::hash_domain("test_binding", b"binding-tile");
    build_test_tvqpack_files(
        &pkg_dir,
        "qwen4-35b",
        "rev-tile-1",
        graph_ref,
        binding_id,
        vec!["ggml.q4_k_v1".to_string()],
        b"q4k-payload-bytes-for-negative-tests",
        None,
        None,
        None,
    )
    .unwrap();

    let sdk = QuantSdkService::new();
    let rec = sdk
        .import_package(&pkg_dir, ImportMode::Copy, &out_dir, true)
        .unwrap();

    let metal = metal_m4_profile();
    let cuda = cuda_h200_profile();

    // 1. FallbackPolicy::Deny rejects device-tile-only format (`KernelUnsupported` exit 60).
    let err = sdk
        .compile_for_device(&rec.artifact_id, &metal, FallbackPolicy::Deny)
        .unwrap_err();
    assert_quant_err(err, QuantErrorCode::KernelUnsupported);

    // 2. Simulated adapter rejected under AllowDeviceTile (`KernelUnsupported` exit 60).
    let mut sim_dev = metal.clone();
    sim_dev.is_simulated = true;
    let err = sdk
        .compile_for_device(&rec.artifact_id, &sim_dev, FallbackPolicy::AllowDeviceTile)
        .unwrap_err();
    assert_quant_err(err, QuantErrorCode::KernelUnsupported);

    // 3. Cross-device receipt reuse MUST be rejected (`DomainMismatch` exit 54).
    let metal_plan = sdk
        .compile_for_device(&rec.artifact_id, &metal, FallbackPolicy::AllowDeviceTile)
        .unwrap();
    assert_eq!(metal_plan.selected_tier, CompiledExecutionTier::DeviceTile);
    let cross_err = sdk.verify_plan_for_device(&metal_plan, &cuda).unwrap_err();
    assert_quant_err(cross_err, QuantErrorCode::DomainMismatch);

    // 4. Orthogonal lossy flags: enabling allow_requantize NEVER unlocks allow_lossy_export!
    sdk.init_hotswap_domain(
        "tenant-neg",
        &rec.artifact_id,
        metal_plan.plan_id,
        BadPageCircuitBreakerConfig::default(),
    )
    .unwrap();
    let lossy_err = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-neg".to_string(),
            artifact_id: rec.artifact_id.clone(),
            compiled_plan: metal_plan.clone(),
            current_device: metal.clone(),
            active_bytes: 1_000,
            staged_bytes: 1_000,
            shared_bytes: 0,
            scratch_bytes: 100,
            reserve_bytes: 100,
            ceiling_bytes: 10_000,
            warmup_probe_ok: true,
            requires_requantize: true,
            requires_lossy_export: true,
            flags: QuantSdkFlags {
                allow_requantize: true,
                allow_lossy_export: false,
                ..QuantSdkFlags::default()
            },
        })
        .unwrap_err();
    assert_quant_err(lossy_err, QuantErrorCode::LossyNotAuthorized);

    // 5. Staging a Metal plan on a CUDA device is rejected (`DomainMismatch` exit 54).
    let cross_stage_err = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-neg".to_string(),
            artifact_id: rec.artifact_id.clone(),
            compiled_plan: metal_plan.clone(),
            current_device: cuda,
            active_bytes: 1_000,
            staged_bytes: 1_000,
            shared_bytes: 0,
            scratch_bytes: 100,
            reserve_bytes: 100,
            ceiling_bytes: 10_000,
            warmup_probe_ok: true,
            requires_requantize: false,
            requires_lossy_export: false,
            flags: QuantSdkFlags::default(),
        })
        .unwrap_err();
    assert_quant_err(cross_stage_err, QuantErrorCode::DomainMismatch);

    // 6. Dry-run stage NEVER emits an activatable token; activating with None fails (exit 64).
    let dry_out = sdk
        .stage_artifact(&StageArtifactRequest {
            isolation_domain: "tenant-neg".to_string(),
            artifact_id: rec.artifact_id.clone(),
            compiled_plan: metal_plan.clone(),
            current_device: metal,
            active_bytes: 1_000,
            staged_bytes: 1_000,
            shared_bytes: 0,
            scratch_bytes: 100,
            reserve_bytes: 100,
            ceiling_bytes: 10_000,
            warmup_probe_ok: true,
            requires_requantize: false,
            requires_lossy_export: false,
            flags: QuantSdkFlags {
                dry_run: true,
                ..QuantSdkFlags::default()
            },
        })
        .unwrap();
    assert!(dry_out.stage_token.is_none());
    let act_err = sdk
        .activate_artifact(&ActivateArtifactRequest {
            isolation_domain: "tenant-neg".to_string(),
            expected_generation: 0,
            stage_token: dry_out.stage_token,
            flags: QuantSdkFlags::default(),
        })
        .unwrap_err();
    assert_quant_err(act_err, QuantErrorCode::SnapshotLeaseConflict);

    // 7. OpenPRX negative tests: raw kernel override -> DomainMismatch (54),
    //    budget-gate bypass / lossy bypass -> LossyNotAuthorized (59),
    //    wrong binding_id -> DomainMismatch (54).
    sdk.publish_prx_alias(
        "tenant-neg",
        "qwen4-alias",
        &rec.artifact_id,
        metal_plan.plan_id,
    )
    .unwrap();

    let raw_k_err = sdk
        .resolve_prx_route(&PrxQuantRouteRequest {
            isolation_domain: "tenant-neg".to_string(),
            published_alias: "qwen4-alias".to_string(),
            binding_id,
            raw_kernel_override: Some("metal_q4k_fused_unsafe".to_string()),
            bypass_budget_gate: false,
            force_lossy_bypass: false,
        })
        .unwrap_err();
    assert_quant_err(raw_k_err, QuantErrorCode::DomainMismatch);

    let bypass_err = sdk
        .resolve_prx_route(&PrxQuantRouteRequest {
            isolation_domain: "tenant-neg".to_string(),
            published_alias: "qwen4-alias".to_string(),
            binding_id,
            raw_kernel_override: None,
            bypass_budget_gate: true,
            force_lossy_bypass: false,
        })
        .unwrap_err();
    assert_quant_err(bypass_err, QuantErrorCode::LossyNotAuthorized);

    let lossy_bypass_err = sdk
        .resolve_prx_route(&PrxQuantRouteRequest {
            isolation_domain: "tenant-neg".to_string(),
            published_alias: "qwen4-alias".to_string(),
            binding_id,
            raw_kernel_override: None,
            bypass_budget_gate: false,
            force_lossy_bypass: true,
        })
        .unwrap_err();
    assert_quant_err(lossy_bypass_err, QuantErrorCode::LossyNotAuthorized);

    let wrong_binding_err = sdk
        .resolve_prx_route(&PrxQuantRouteRequest {
            isolation_domain: "tenant-neg".to_string(),
            published_alias: "qwen4-alias".to_string(),
            binding_id: Digest::hash_domain("wrong", b"mismatch"),
            raw_kernel_override: None,
            bypass_budget_gate: false,
            force_lossy_bypass: false,
        })
        .unwrap_err();
    assert_quant_err(wrong_binding_err, QuantErrorCode::DomainMismatch);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q78_import_pos() {
    let base = unique_test_dir("q78_import_pos");
    let src_parent = base.join("ephemeral_source_parent");
    let src_pkg = src_parent.join("ds41_signed_engram");
    let standalone_out = base.join("clean_env/standalone_copy");
    let ref_pkg = base.join("ref_source");

    let sk = test_signing_key(0x78);
    let pk = sk.verifying_key().to_bytes();
    let graph_ref = Digest::hash_domain("q78_graph", b"ds41-engram");
    let binding_id = Digest::hash_domain("q78_binding", b"ds41-engram-binding");

    // Include 18 Engram rows (264 B each, across two 4 KiB pages: 15 + 3 rows) with Ed25519 signature!
    let mut engram_raw = vec![0_u8; 18 * 264];
    for (idx, b) in engram_raw.iter_mut().enumerate() {
        *b = ((idx * 17 + 5) & 0xff) as u8;
    }

    let expected_root = build_test_tvqpack_files(
        &src_pkg,
        "deepseek-v4.1-flash",
        "rev-q78-signed",
        graph_ref,
        binding_id,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"ds41-signed-weight-payload-bytes",
        Some((3, 18, 4096, engram_raw.clone())),
        None,
        Some(("release-ed25519-v1", &sk)),
    )
    .unwrap();

    let sdk = QuantSdkService::new();
    sdk.register_trusted_package_pubkey("release-ed25519-v1", pk)
        .unwrap();
    sdk.set_require_signed_packages(true).unwrap();

    // Dry-run import creates zero files and registers zero entries!
    let dry_rec = sdk
        .import_package_with_flags(
            &src_pkg,
            ImportMode::Copy,
            &standalone_out,
            true,
            QuantSdkFlags {
                dry_run: true,
                offline: true,
                ..QuantSdkFlags::default()
            },
        )
        .unwrap();
    assert!(dry_rec.dry_run);
    assert!(!dry_rec.persisted);
    assert!(!standalone_out.exists());
    assert!(sdk.list_registered_artifacts().unwrap().is_empty());

    // Real ImportMode::Copy validates Ed25519 signature, .qidx, 4 MiB shard & Engram small-page roots.
    let imported = sdk
        .import_package(&src_pkg, ImportMode::Copy, &standalone_out, true)
        .unwrap();
    assert_eq!(imported.locked_root_digest, expected_root);
    assert_eq!(imported.engram_table_count, 1);
    assert_eq!(imported.shard_count, 2);
    assert!(imported.signed);
    assert!(imported.persisted);

    // Clean-environment independence test: DELETE the entire parent source directory!
    fs::remove_dir_all(&src_parent).unwrap();
    assert!(!src_pkg.exists());

    // Standalone imported package MUST still verify, inspect, and compile cleanly!
    let post_delete_insp = sdk
        .verify_registered_artifact(&imported.artifact_id)
        .unwrap();
    assert_eq!(post_delete_insp.root_digest, expected_root);
    assert_eq!(post_delete_insp.engram_tables.len(), 1);
    let plan = sdk
        .compile_for_device(
            &imported.artifact_id,
            &metal_m4_profile(),
            FallbackPolicy::Deny,
        )
        .unwrap();
    assert_eq!(plan.selected_tier, CompiledExecutionTier::Fused);

    // Also test ImportMode::Reference locking read-only root digest in place without copying!
    build_test_tvqpack_files(
        &ref_pkg,
        "deepseek-v4.1-flash",
        "rev-q78-ref",
        graph_ref,
        Digest::hash_domain("q78_binding", b"ds41-ref-binding"),
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"ds41-ref-payload-bytes",
        Some((1, 4, 4096, engram_raw[..4 * 264].to_vec())),
        None,
        Some(("release-ed25519-v1", &sk)),
    )
    .unwrap();
    let unused_out = base.join("should_not_be_created");
    let ref_rec = sdk
        .import_package(&ref_pkg, ImportMode::Reference, &unused_out, true)
        .unwrap();
    assert_eq!(ref_rec.mode, ImportMode::Reference);
    assert!(!unused_out.exists());
    sdk.verify_registered_artifact(&ref_rec.artifact_id)
        .unwrap();

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q78_import_neg() {
    let base = unique_test_dir("q78_import_neg");
    let ref_pkg = base.join("ref_drift");
    let bad_cap_pkg = base.join("bad_cap");
    let bad_sig_pkg = base.join("bad_sig");
    let delta_pkg = base.join("delta_pkg");

    let sk = test_signing_key(0x55);
    let pk = sk.verifying_key().to_bytes();
    let other_sk = test_signing_key(0x66);
    let graph_ref = Digest::hash_domain("q78_neg_graph", b"ds41");
    let binding_id = Digest::hash_domain("q78_neg_binding", b"ds41");

    let sdk = QuantSdkService::new();
    sdk.register_trusted_package_pubkey("trusted-k1", pk)
        .unwrap();

    // 1. Offline=true rejects remote URI source (`ClosureIncomplete` exit 58).
    let remote_err = sdk
        .import_package(
            Path::new("https://example.invalid/model.tvqpack"),
            ImportMode::Copy,
            &base.join("out_remote"),
            true,
        )
        .unwrap_err();
    assert_quant_err(remote_err, QuantErrorCode::ClosureIncomplete);

    // 2. Unsupported required capability rejected (`UnknownFormat` exit 50).
    build_test_tvqpack_files(
        &bad_cap_pkg,
        "deepseek-v4.1-flash",
        "rev-bad-cap",
        graph_ref,
        binding_id,
        vec!["tv.future_unknown_cap_v99".to_string()],
        b"payload",
        None,
        None,
        Some(("trusted-k1", &sk)),
    )
    .unwrap();
    let cap_err = sdk
        .import_package(&bad_cap_pkg, ImportMode::Copy, &base.join("out_cap"), true)
        .unwrap_err();
    assert_quant_err(cap_err, QuantErrorCode::UnknownFormat);

    // 3. Invalid Ed25519 signature (signed by wrong key under trusted key_id) -> MerkleVerifyFailed (62).
    build_test_tvqpack_files(
        &bad_sig_pkg,
        "deepseek-v4.1-flash",
        "rev-bad-sig",
        graph_ref,
        binding_id,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"payload-sig",
        None,
        None,
        Some(("trusted-k1", &other_sk)),
    )
    .unwrap();
    let sig_err = sdk
        .import_package(&bad_sig_pkg, ImportMode::Copy, &base.join("out_sig"), true)
        .unwrap_err();
    assert_quant_err(sig_err, QuantErrorCode::MerkleVerifyFailed);

    // 4. Unmaterialized Delta package rejected in standalone Copy mode (`ClosureIncomplete` exit 58).
    build_test_tvqpack_files(
        &delta_pkg,
        "deepseek-v4.1-flash",
        "rev-delta",
        graph_ref,
        binding_id,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"delta-payload",
        None,
        Some(TvqParentDependency {
            parent_root_digest: Digest::hash_domain("parent", b"root"),
            parent_binding_id: Digest::hash_domain("parent", b"bind"),
        }),
        Some(("trusted-k1", &sk)),
    )
    .unwrap();
    let delta_err = sdk
        .import_package(&delta_pkg, ImportMode::Copy, &base.join("out_delta"), true)
        .unwrap_err();
    assert_quant_err(delta_err, QuantErrorCode::ClosureIncomplete);

    // 5. ImportMode::Reference locks read-only root digest and REFUSES start/compile on digest OR path drift!
    let mut engram_raw = vec![0x2a_u8; 3 * 264];
    engram_raw[0] = 0x7f;
    build_test_tvqpack_files(
        &ref_pkg,
        "deepseek-v4.1-flash",
        "rev-ref-drift",
        graph_ref,
        binding_id,
        vec!["tv.ds_ih4_swar_v1".to_string()],
        b"reference-locked-payload",
        Some((2, 3, 4096, engram_raw)),
        None,
        Some(("trusted-k1", &sk)),
    )
    .unwrap();
    let ref_rec = sdk
        .import_package(&ref_pkg, ImportMode::Reference, &base.join("unused"), true)
        .unwrap();

    // Flip 1 byte in the Engram small-page shard -> digest drift caught (`MerkleVerifyFailed` exit 62)!
    let engram_path = ref_pkg.join("tables/engram_l2_p4096.tvq");
    let mut engram_bytes = fs::read(&engram_path).unwrap();
    engram_bytes[0] ^= 0x01;
    fs::write(&engram_path, &engram_bytes).unwrap();
    let tamper_err = sdk
        .compile_for_device(
            &ref_rec.artifact_id,
            &metal_m4_profile(),
            FallbackPolicy::Deny,
        )
        .unwrap_err();
    assert_quant_err(tamper_err, QuantErrorCode::MerkleVerifyFailed);

    // Restore byte, then move/remove source path -> path drift caught (`ClosureIncomplete` exit 58)!
    engram_bytes[0] ^= 0x01;
    fs::write(&engram_path, &engram_bytes).unwrap();
    sdk.verify_registered_artifact(&ref_rec.artifact_id)
        .unwrap();
    let moved_pkg = base.join("ref_moved_away");
    fs::rename(&ref_pkg, &moved_pkg).unwrap();
    let path_drift_err = sdk
        .verify_registered_artifact(&ref_rec.artifact_id)
        .unwrap_err();
    assert_quant_err(path_drift_err, QuantErrorCode::ClosureIncomplete);

    let _ = fs::remove_dir_all(&base);
}
