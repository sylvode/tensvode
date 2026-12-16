#[test]
fn t_q78_cli_pos() {
    let base = fresh_test_dir("q78_pos");
    let snap = base.join("ds41_snapshot");
    write_synthetic_ds41_snapshot(&snap);

    // 1. inspect -> decompose -> inventory -> compose (rev 0) -> build R1 standalone
    let insp_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "inspect",
        "--source",
        snap.to_str().unwrap(),
        "--json",
        "--offline",
    ]))
    .unwrap();
    assert!(insp_raw.contains("canonical_digest"));

    let ws = base.join("ds41_ws");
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

    let inv_file = base.join("inventory.json");
    let inv_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "inventory",
        "--source",
        ws.to_str().unwrap(),
        "--out",
        inv_file.to_str().unwrap(),
    ]))
    .unwrap();
    let inv_doc: serde_json::Value = serde_json::from_str(&inv_raw).unwrap();
    assert_eq!(
        inv_doc["canonical_ds41_1214"]["total_schema_keys"].as_u64(),
        Some(96_085)
    );

    let comp_r0 = base.join("composed_r0");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "0",
        "--out",
        comp_r0.to_str().unwrap(),
    ]))
    .unwrap();

    let pkg_r1 = base.join("pkg_r1");
    let b1_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_r0.to_str().unwrap(),
        "--preserve-source",
        "--engram-page-size",
        "16384",
        "--standalone",
        "--out",
        pkg_r1.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let b1: serde_json::Value = serde_json::from_str(&b1_raw).unwrap();
    assert_eq!(b1["engram_table_count"].as_u64(), Some(2));
    assert_eq!(b1["is_delta"].as_bool(), Some(false));

    // 2. extract logical expert origin_id=91 on layer 14 into workspace donors/
    let donor_path = ws.join("donors/layer14_origin91.tvd");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "extract",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "0",
        "--layer",
        "14",
        "--expert",
        "91",
        "--out",
        donor_path.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(donor_path.is_file());

    // 3. edit --dry-run (zero mutation!) -> edit --commit --expect-revision 0 (swap [7,91] + replace logical 7!)
    let patch_file = base.join("edit_swap_replace.json");
    fs::write(
        &patch_file,
        r#"{
  "schema": "tv-ds-edit/v1",
  "base_lock": "source.lock.json",
  "expected_revision": 0,
  "allow_requantize": false,
  "operations": [
    {"op": "reorder_storage", "layer": 14, "swap_origin_ids": [7, 91]},
    {"op": "replace_expert", "layer": 14, "origin_id": 7, "donor": "donors/layer14_origin91.tvd", "router_policy": "keep_target", "projections": ["gate", "up", "down"]}
  ],
  "require": {"top_k": 6, "shared": 1, "allow_dangling_edges": false}
}"#,
    )
    .unwrap();

    let dry_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--patch",
        patch_file.to_str().unwrap(),
        "--dry-run",
        "--expect-revision",
        "0",
    ]))
    .unwrap();
    let dry_doc: serde_json::Value = serde_json::from_str(&dry_raw).unwrap();
    assert_eq!(dry_doc["committed"].as_bool(), Some(false));
    assert_eq!(dry_doc["activatable"].as_bool(), Some(false));
    assert_eq!(dry_doc["status"].as_str(), Some("DRY_RUN_ONLY"));

    let commit_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--patch",
        patch_file.to_str().unwrap(),
        "--expect-revision",
        "0",
        "--commit",
    ]))
    .unwrap();
    let commit_doc: serde_json::Value = serde_json::from_str(&commit_raw).unwrap();
    assert_eq!(commit_doc["new_revision"].as_u64(), Some(1));

    // 4. compose rev 1 -> build --delta-from R1 -> materialize standalone!
    let comp_r1 = base.join("composed_r1");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "1",
        "--out",
        comp_r1.to_str().unwrap(),
    ]))
    .unwrap();

    let pkg_delta = base.join("pkg_delta");
    let bd_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_r1.to_str().unwrap(),
        "--preserve-source",
        "--delta-from",
        pkg_r1.to_str().unwrap(),
        "--out",
        pkg_delta.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let bd: serde_json::Value = serde_json::from_str(&bd_raw).unwrap();
    assert_eq!(bd["is_delta"].as_bool(), Some(true));
    assert!(bd["segment_count"].as_u64().unwrap() < b1["segment_count"].as_u64().unwrap());

    let pkg_mat = base.join("pkg_materialized");
    let mat_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "materialize",
        "--package",
        pkg_delta.to_str().unwrap(),
        "--parent",
        pkg_r1.to_str().unwrap(),
        "--out",
        pkg_mat.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let mat: serde_json::Value = serde_json::from_str(&mat_raw).unwrap();
    assert_eq!(mat["has_parent_dependency"].as_bool(), Some(false));
    assert_eq!(mat["engram_table_count"].as_u64(), Some(2));

    // 5. undo 1 -> compose -> build -> diff --logical --require-equal vs R1!
    let undo_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--undo",
        "1",
    ]))
    .unwrap();
    let undo_doc: serde_json::Value = serde_json::from_str(&undo_raw).unwrap();
    assert_eq!(undo_doc["new_revision"].as_u64(), Some(0));

    let comp_undo = base.join("composed_undo");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "0",
        "--out",
        comp_undo.to_str().unwrap(),
    ]))
    .unwrap();
    let pkg_undo = base.join("pkg_undo");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_undo.to_str().unwrap(),
        "--preserve-source",
        "--engram-page-size",
        "16384",
        "--standalone",
        "--out",
        pkg_undo.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let diff_undo_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "diff",
        "--left",
        pkg_r1.to_str().unwrap(),
        "--right",
        pkg_undo.to_str().unwrap(),
        "--logical",
        "--require-equal",
        "--json",
    ]))
    .unwrap();
    let diff_undo: serde_json::Value = serde_json::from_str(&diff_undo_raw).unwrap();
    assert_eq!(diff_undo["logical_equal"].as_bool(), Some(true));
    assert_eq!(diff_undo["identical"].as_bool(), Some(true));

    // Also prove pure `reorder_storage` keeps `logical_equal == true` even when physical order differs!
    let reorder_patch = base.join("reorder_only.json");
    fs::write(
        &reorder_patch,
        r#"{"schema":"tv-ds-edit/v1","base_lock":"source.lock.json","expected_revision":0,"operations":[{"op":"reorder_storage","layer":14,"swap_origin_ids":[7,91]}],"require":{"top_k":6,"shared":1,"allow_dangling_edges":false}}"#,
    )
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--patch",
        reorder_patch.to_str().unwrap(),
        "--expect-revision",
        "0",
        "--commit",
    ]))
    .unwrap();
    let comp_reord = base.join("composed_reord");
    let pkg_reord = base.join("pkg_reord");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "1",
        "--out",
        comp_reord.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_reord.to_str().unwrap(),
        "--preserve-source",
        "--engram-page-size",
        "16384",
        "--standalone",
        "--out",
        pkg_reord.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let diff_reord_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "diff",
        "--left",
        pkg_r1.to_str().unwrap(),
        "--right",
        pkg_reord.to_str().unwrap(),
        "--logical",
        "--require-equal",
        "--json",
    ]))
    .unwrap();
    let diff_reord: serde_json::Value = serde_json::from_str(&diff_reord_raw).unwrap();
    assert_eq!(diff_reord["identical"].as_bool(), Some(false));
    assert_eq!(diff_reord["logical_equal"].as_bool(), Some(true));

    // 6. DELETE parent (`pkg_r1`), source (`ds41_snapshot`), and delta (`pkg_delta`)!
    //    Then import materialized standalone -> delete materialized -> compile -> verify!
    fs::remove_dir_all(&pkg_r1).unwrap();
    fs::remove_dir_all(&snap).unwrap();
    fs::remove_dir_all(&pkg_delta).unwrap();

    let pkg_imported = base.join("pkg_imported_copy");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "import",
        "--package",
        pkg_mat.to_str().unwrap(),
        "--mode",
        "copy",
        "--out",
        pkg_imported.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    fs::remove_dir_all(&pkg_mat).unwrap();

    let plan_out = base.join("ds41_metal_plan.json");
    let compile_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compile",
        "--package",
        pkg_imported.to_str().unwrap(),
        "--device",
        "metal",
        "--fallback",
        "deny",
        "--out",
        plan_out.to_str().unwrap(),
    ]))
    .unwrap();
    let compile_doc: serde_json::Value = serde_json::from_str(&compile_raw).unwrap();
    assert_eq!(compile_doc["selected_tier"].as_str(), Some("Fused"));

    let verify_report = base.join("ds41_verify_report.json");
    let ver_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg_imported.to_str().unwrap(),
        "--report",
        verify_report.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let ver_doc: serde_json::Value = serde_json::from_str(&ver_raw).unwrap();
    assert_eq!(ver_doc["status"].as_str(), Some("PASS"));
    assert_eq!(ver_doc["merkle_4m_verified"].as_bool(), Some(true));
    assert_eq!(ver_doc["engram_small_page_verified"].as_bool(), Some(true));
    assert_eq!(ver_doc["has_parent_dependency"].as_bool(), Some(false));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q78_cli_neg() {
    let base = fresh_test_dir("q78_neg");
    let snap = base.join("ds41_snap");
    write_synthetic_ds41_snapshot(&snap);

    let ws = base.join("ws");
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
    let comp_r0 = base.join("comp_r0");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "0",
        "--out",
        comp_r0.to_str().unwrap(),
    ]))
    .unwrap();
    let pkg_r1 = base.join("pkg_r1");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_r0.to_str().unwrap(),
        "--preserve-source",
        "--engram-page-size",
        "16384",
        "--standalone",
        "--out",
        pkg_r1.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();

    // 1. Stale CAS `--expect-revision` fails with exit 64 (`SnapshotLeaseConflict`).
    let patch = base.join("patch.json");
    fs::write(
        &patch,
        r#"{"schema":"tv-ds-edit/v1","base_lock":"source.lock.json","expected_revision":0,"operations":[{"op":"mask","layer":14,"origin_ids":[7]}],"require":{"top_k":6,"shared":1,"allow_dangling_edges":false}}"#,
    )
    .unwrap();
    let cas_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--patch",
        patch.to_str().unwrap(),
        "--expect-revision",
        "99",
        "--commit",
    ]))
    .unwrap_err();
    assert_eq!(
        cas_err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(map_error_to_exit_code(&cas_err), 64);

    // 2. Commit mask, build delta -> import delta in Copy mode MUST fail with exit 58!
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "edit",
        "--workspace",
        ws.to_str().unwrap(),
        "--patch",
        patch.to_str().unwrap(),
        "--expect-revision",
        "0",
        "--commit",
    ]))
    .unwrap();
    let comp_r1 = base.join("comp_r1");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "compose",
        "--workspace",
        ws.to_str().unwrap(),
        "--revision",
        "1",
        "--out",
        comp_r1.to_str().unwrap(),
    ]))
    .unwrap();
    let pkg_delta = base.join("pkg_delta");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_r1.to_str().unwrap(),
        "--preserve-source",
        "--delta-from",
        pkg_r1.to_str().unwrap(),
        "--out",
        pkg_delta.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let imp_delta_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "import",
        "--package",
        pkg_delta.to_str().unwrap(),
        "--mode",
        "copy",
        "--out",
        base.join("bad_copy").to_str().unwrap(),
        "--offline",
    ]))
    .unwrap_err();
    assert_eq!(
        imp_delta_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(map_error_to_exit_code(&imp_delta_err), 58);

    // 3. `materialize` with missing or wrong parent MUST fail with exact exit `31`!
    let missing_parent_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "materialize",
        "--package",
        pkg_delta.to_str().unwrap(),
        "--parent",
        base.join("no_such_parent").to_str().unwrap(),
        "--out",
        base.join("bad_mat1").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(
        map_error_to_exit_code(&missing_parent_err),
        DELTA_PARENT_VERIFY_EXIT_CODE
    );
    assert_eq!(DELTA_PARENT_VERIFY_EXIT_CODE, 31);

    let wrong_parent = base.join("wrong_parent");
    execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        comp_r1.to_str().unwrap(),
        "--preserve-source",
        "--standalone",
        "--out",
        wrong_parent.to_str().unwrap(),
    ]))
    .unwrap();
    let wrong_parent_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "materialize",
        "--package",
        pkg_delta.to_str().unwrap(),
        "--parent",
        wrong_parent.to_str().unwrap(),
        "--out",
        base.join("bad_mat2").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(map_error_to_exit_code(&wrong_parent_err), 31);

    // 4. `diff --logical --require-equal` on genuinely diverged packages fails with exit 54!
    let diff_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "diff",
        "--left",
        pkg_r1.to_str().unwrap(),
        "--right",
        wrong_parent.to_str().unwrap(),
        "--logical",
        "--require-equal",
    ]))
    .unwrap_err();
    assert_eq!(diff_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(map_error_to_exit_code(&diff_err), 54);

    // 5. Tampering 1 byte in a weight shard fails `tv quant verify` with exit 62 (`MerkleVerifyFailed`)!
    let shard0 = pkg_r1.join("weights/shard_0000_a64.tvq");
    let mut bytes = fs::read(&shard0).unwrap();
    bytes[0] ^= 0xff;
    fs::write(&shard0, &bytes).unwrap();
    let tamper_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "verify",
        "--package",
        pkg_r1.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap_err();
    assert_eq!(
        tamper_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(map_error_to_exit_code(&tamper_err), 62);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q01_pos() {
    let root = repo_root_dir();

    // 1. All 5 frozen `quant/contracts/*.v1.schema.json` contracts exist & parse cleanly.
    for schema_name in [
        "quant-verify-receipt.v1.schema.json",
        "tv-ds-edit.v1.schema.json",
        "tv-ds-profile.v1.schema.json",
        "tv-handoff.v1.schema.json",
        "tvqpack-manifest.v1.schema.json",
    ] {
        let p = root.join("quant/contracts").join(schema_name);
        let raw = fs::read_to_string(&p).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert!(
            val.get("$schema").is_some(),
            "{schema_name} missing $schema"
        );
        assert!(val.get("$id").is_some(), "{schema_name} missing $id");
        assert_eq!(
            val.get("additionalProperties")
                .and_then(serde_json::Value::as_bool),
            Some(false),
            "{schema_name} must enforce additionalProperties=false"
        );
    }

    // 2. Root Cargo.toml declares exact 229 unique workspace members including all 13 `quant/*` crates.
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let members: Vec<&str> = cargo_toml
        .lines()
        .skip_while(|l| !l.trim_start().starts_with("members = ["))
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with(']'))
        .filter_map(|l| {
            l.trim()
                .trim_end_matches(',')
                .strip_prefix('"')?
                .strip_suffix('"')
        })
        .collect();
    assert_eq!(members.len(), 229);
    let quant_members: Vec<&&str> = members.iter().filter(|m| m.starts_with("quant/")).collect();
    assert_eq!(quant_members.len(), 13);

    // 3. `cli/cli-core/Cargo.toml` ONLY depends on whitelisted `tensvode-quant-pack` & `tensvode-quant-bench`!
    let cli_toml = fs::read_to_string(root.join("cli/cli-core/Cargo.toml")).unwrap();
    let mut quant_deps: Vec<&str> = cli_toml
        .lines()
        .filter_map(|l| {
            let trimmed = l.trim();
            if trimmed.starts_with("tensvode-quant-") {
                trimmed.split(['.', '=', ' ']).next()
            } else {
                None
            }
        })
        .collect();
    quant_deps.sort_unstable();
    assert_eq!(
        quant_deps,
        vec!["tensvode-quant-bench", "tensvode-quant-pack"]
    );

    // 4. `scripts/check_dep_dag.py` declares EXPECTED_WORKSPACE_MEMBERS = 229 and <= 40 whitelist cap.
    let dag_py = fs::read_to_string(root.join("scripts/check_dep_dag.py")).unwrap();
    assert!(dag_py.contains("EXPECTED_WORKSPACE_MEMBERS = 229"));
    assert!(dag_py.contains("(\"tensvode-cli-core\", \"tensvode-quant-bench\")"));
    assert!(dag_py.contains("(\"tensvode-cli-core\", \"tensvode-quant-pack\")"));
}

#[test]
fn t_q01_neg() {
    // Reject forbidden `tensvode-cli-core -> quant/*` edges not in the reviewed whitelist!
    let allowed_cli_quant = ["tensvode-quant-bench", "tensvode-quant-pack"];
    for forbidden in [
        "tensvode-quant-core",
        "tensvode-quant-ir",
        "tensvode-quant-codec",
        "tensvode-quant-ops",
        "tensvode-quant-calibration",
        "tensvode-quant-planner",
        "tensvode-quant-lowering",
        "tensvode-quant-recovery",
    ] {
        assert!(!allowed_cli_quant.contains(&forbidden));
    }

    // Verify `scripts/check_dep_dag.py` embeds all 5 mandatory Q01 negative reverse-edge assertions.
    let dag_py = fs::read_to_string(repo_root_dir().join("scripts/check_dep_dag.py")).unwrap();
    for forbidden_edge in [
        "(\"tensvode-core-dtype\", \"tensvode-quant-core\"",
        "(\"tensvode-quant-core\", \"tensvode-backend-device\"",
        "(\"tensvode-quant-ops\", \"tensvode-cpu-quant\"",
        "(\"tensvode-metal-quant\", \"tensvode-cuda-quant\"",
        "(\"tensvode-engine-sdk\", \"tensvode-quant-bench\"",
    ] {
        assert!(
            dag_py.contains(forbidden_edge),
            "check_dep_dag.py missing negative self-test for {forbidden_edge}"
        );
    }
}

#[test]
fn t_q03_pos() {
    let base = fresh_test_dir("q03_pos");
    let gguf_path = base.join("q40_18b_q80_34b.gguf");
    build_multitensor_q40_q80_gguf(&gguf_path);

    // 1. Standard GGML Q4_0 (18 B / 32) & Q8_0 (34 B / 32) multi-tensor aligned roundtrip.
    let reader = ShardedGgufReader::open(&gguf_path).unwrap();
    let q4_info = reader.tensor_info("blk.0.attn_q.weight").unwrap();
    let q8_info = reader.tensor_info("blk.0.attn_k.weight").unwrap();
    assert_eq!(q4_info.ggml_type, GGML_TYPE_Q4_0);
    assert_eq!(q4_info.byte_len, 36); // 2 * 18B
    assert_eq!(q8_info.ggml_type, GGML_TYPE_Q8_0);
    assert_eq!(q8_info.byte_len, 68); // 2 * 34B

    let q4_vals = reader.read_tensor_f32("blk.0.attn_q.weight").unwrap();
    assert_eq!(q4_vals.len(), 64);
    assert!((q4_vals[0] - 0.5).abs() < 1e-5);
    assert!((q4_vals[32] - 0.25).abs() < 1e-5);

    let q8_vals = reader.read_tensor_f32("blk.0.attn_k.weight").unwrap();
    assert_eq!(q8_vals.len(), 64);
    assert!((q8_vals[0] - (-4.0)).abs() < 1e-5);
    assert!((q8_vals[16] - 0.0).abs() < 1e-5);
    assert!((q8_vals[32] - (-8.0)).abs() < 1e-5);

    // 2. `tv quant inspect` cleanly inspects the multi-tensor GGUF offline.
    let out = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "inspect",
        "--source",
        gguf_path.to_str().unwrap(),
        "--json",
        "--offline",
    ]))
    .unwrap();
    let doc: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(doc["format"].as_str(), Some("gguf"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q03_neg() {
    let base = fresh_test_dir("q03_neg");

    // 1. Unproven legacy 20B Q4_0 and 36B Q8_0 blobs MUST fail closed with AmbiguousLegacy (exit 51)!
    let leg_q40 = base.join("unproven_q40_20b.bin");
    let leg_q80 = base.join("unproven_q80_36b.bin");
    fs::write(&leg_q40, build_legacy_q40_20b(0.5)).unwrap();
    fs::write(&leg_q80, build_legacy_q80_36b(0.25)).unwrap();

    for (src, fmt) in [
        (&leg_q40, LegacyFormatKind::TvLegacyQ40F32sV0),
        (&leg_q80, LegacyFormatKind::TvLegacyQ80F32sV0),
    ] {
        let cli_err = execute_tv_cli(&sv(&[
            "tv",
            "quant",
            "migrate",
            "--source",
            src.to_str().unwrap(),
            "--out",
            base.join("out").to_str().unwrap(),
            "--offline",
        ]))
        .unwrap_err();
        assert_eq!(cli_err.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));
        assert_eq!(map_error_to_exit_code(&cli_err), 51);

        let rb_err =
            verify_legacy_rollback_target(&fs::read(src).unwrap(), "unproven-rb", fmt, 32, None)
                .unwrap_err();
        assert_eq!(rb_err.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));
        assert_eq!(rb_err.cli_exit_code(), 51);
    }

    // 2. Provenance file with empty generator_tag or zero manifest_sha256 also fails exit 51!
    let bad_prov = base.join("bad_prov.json");
    fs::write(
        &bad_prov,
        format!(
            r#"{{"generator_tag":"   ","manifest_sha256":"{}","format":"legacy.tv_q40_f32s_v0"}}"#,
            Digest::zero().to_hex()
        ),
    )
    .unwrap();
    let bad_prov_err = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "migrate",
        "--source",
        leg_q40.to_str().unwrap(),
        "--provenance",
        bad_prov.to_str().unwrap(),
        "--out",
        base.join("out2").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert_eq!(
        bad_prov_err.quant_code(),
        Some(QuantErrorCode::AmbiguousLegacy)
    );
    assert_eq!(map_error_to_exit_code(&bad_prov_err), 51);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_q46_pos() {
    let cand = Digest::hash_domain("cand", b"q46_pos");
    let receipt = make_valid_v08_receipt("rcpt_v08_valid", cand);
    receipt.validate().unwrap();
    assert!(receipt.discovery.as_ref().unwrap().unique_match_all_eq_1);
    assert_eq!(receipt.discovery.as_ref().unwrap().ignored_count, 0);
}

#[test]
fn t_q46_neg() {
    let cand = Digest::hash_domain("cand", b"q46_neg");

    // 1. SIMULATED evidence claiming PASS -> KernelUnsupported (exit 60).
    let mut sim = make_valid_v08_receipt("rcpt_sim", cand);
    sim.evidence_level = EvidenceLevel::Simulated;
    let sim_err = sim.validate().unwrap_err();
    assert_eq!(
        sim_err.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(map_error_to_exit_code(&sim_err), 60);

    // 2. Software rasterizer (`llvmpipe`) claiming hardware_measured PASS -> exit 60.
    let mut sw = make_valid_v08_receipt("rcpt_llvmpipe", cand);
    sw.hardware.device_name = "llvmpipe (LLVM 19.1)".to_string();
    assert_eq!(sw.validate().unwrap_err().cli_exit_code(), 60);

    // 3. V08 PASS with zero GPU queue completions -> exit 60.
    let mut zero_q = make_valid_v08_receipt("rcpt_zero_q", cand);
    zero_q.hardware.queue_completions = 0;
    assert_eq!(zero_q.validate().unwrap_err().cli_exit_code(), 60);

    // 4. Non-unique test discovery (`unique_match_all_eq_1 = false`) -> ClosureIncomplete (exit 58).
    let mut dup_disc = make_valid_v08_receipt("rcpt_dup_disc", cand);
    dup_disc.discovery.as_mut().unwrap().unique_match_all_eq_1 = false;
    assert_eq!(dup_disc.validate().unwrap_err().cli_exit_code(), 58);

    // 5. Ignored test case under PASS -> ClosureIncomplete (exit 58).
    let mut ign = make_valid_v08_receipt("rcpt_ignored", cand);
    ign.discovery.as_mut().unwrap().ignored_count = 1;
    assert_eq!(ign.validate().unwrap_err().cli_exit_code(), 58);

    // 6. Open I/O ledger (`prefetched != consumed + wasted + outstanding`) -> BlockGeometry (exit 52).
    let mut bad_io = make_valid_v08_receipt("rcpt_bad_io", cand);
    bad_io.io_ledger.as_mut().unwrap().prefetched = 999;
    assert_eq!(bad_io.validate().unwrap_err().cli_exit_code(), 52);

    // 7. Bad page entered kernel -> MerkleVerifyFailed (exit 62).
    let mut bad_page = make_valid_v08_receipt("rcpt_bad_page", cand);
    bad_page.io_ledger.as_mut().unwrap().bad_data_entered_kernel = 1;
    assert_eq!(bad_page.validate().unwrap_err().cli_exit_code(), 62);
}

#[test]
fn t_q48_pos() {
    // 1. Clean-environment offline reproducibility across two distinct host directories:
    //    identical content -> BIT-IDENTICAL root_digest, binding_id, and canonical_digest!
    let env_a = fresh_test_dir("q48_repro_alpha");
    let env_b = fresh_test_dir("q48_repro_beta");
    let snap_a = env_a.join("snap");
    let snap_b = env_b.join("snap");
    write_synthetic_ds41_snapshot(&snap_a);
    write_synthetic_ds41_snapshot(&snap_b);

    let pkg_a = env_a.join("pkg");
    let pkg_b = env_b.join("pkg");
    let out_a = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        snap_a.to_str().unwrap(),
        "--preserve-source",
        "--standalone",
        "--out",
        pkg_a.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let out_b = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "build",
        "--source",
        snap_b.to_str().unwrap(),
        "--preserve-source",
        "--standalone",
        "--out",
        pkg_b.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    assert_eq!(
        out_a, out_b,
        "clean offline build output must be bit-identical across host paths"
    );
    assert!(
        !out_a.contains(env_a.to_str().unwrap()),
        "output must not leak host path"
    );

    // 2. Zero cloud cost accounting in `tv quant bench` + sealed EvidenceAuditBundle.
    let bench_raw = execute_tv_cli(&sv(&[
        "tv",
        "quant",
        "bench",
        "--package",
        pkg_a.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap();
    let bench_doc: serde_json::Value = serde_json::from_str(&bench_raw).unwrap();
    assert_eq!(bench_doc["cloud_cost_usd"].as_f64(), Some(0.0));
    assert_eq!(bench_doc["offline"].as_bool(), Some(true));

    let cand = Digest::hash_domain("cand", b"q48_clean_release");
    let rcpt = make_valid_v08_receipt("rcpt_clean_r1", cand);
    let pkg_root = Digest::hash_domain("pkg_root", b"r1_clean");
    let anchors = vec![RollbackAnchor {
        anchor_id: "r1_anchor".to_string(),
        package_root_digest: pkg_root,
        verified_cold_start: true,
    }];
    let f12 = F12ReleaseIndex::build_and_verify(
        cand,
        &[F12IndexEntry {
            key: F12MatrixKey {
                model_rev: "ds41-flash-1214".to_string(),
                edit_rev: 0,
                package_root_digest: pkg_root,
                codec_id: "tv.ds_mxfp4_v1".to_string(),
                residency_mode: ResidencyMode::B,
                device_target: "apple-m5-max-128gb".to_string(),
                context_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
                concurrency_slots: 4,
                branch_capabilities: vec!["tv.engram.pages.v1".to_string()],
            },
            profile: "R1".to_string(),
            release_scope: ReleaseScope::Production,
            receipt_id: "rcpt_clean_r1".to_string(),
            candidate_sha256: cand,
            evidence_origin: EvidenceOrigin::LocalVerifiedReceipt,
            delta_nll_ci95_ub: 0.015,
            code_exec_drop_pp: 0.2,
            rollback_target_digest: Some(pkg_root),
        }],
        std::slice::from_ref(&rcpt),
        anchors,
    )
    .unwrap();
    let lic = LicenseAttribution {
        component_name: "serde".to_string(),
        spdx_license: "MIT OR Apache-2.0".to_string(),
        copyright_holder: "Serde Contributors".to_string(),
        notice_included: true,
    };
    let bundle = EvidenceAuditBundle::audit_and_seal(
        cand,
        "release/clean-candidate-v1",
        vec![rcpt],
        full_ablation_archives(),
        vec![lic],
        Some(f12),
        true,
    )
    .unwrap();
    assert_ne!(bundle.bundle_digest, Digest::zero());
    let _ = fs::remove_dir_all(&env_a);
    let _ = fs::remove_dir_all(&env_b);
}

#[test]
fn t_q48_neg() {
    let cand_a = Digest::hash_domain("cand", b"sha_dirty_a");
    let cand_b = Digest::hash_domain("cand", b"sha_dirty_b");
    let rcpt_b = make_valid_v08_receipt("rcpt_b", cand_b);
    let lic = LicenseAttribution {
        component_name: "serde".to_string(),
        spdx_license: "MIT OR Apache-2.0".to_string(),
        copyright_holder: "Serde Contributors".to_string(),
        notice_included: true,
    };

    // 1. Cross-SHA / dirty-tree receipt splicing blocked -> MerkleVerifyFailed (exit 62).
    let splice_err = EvidenceAuditBundle::audit_and_seal(
        cand_a,
        "release/dirty-splice",
        vec![rcpt_b],
        full_ablation_archives(),
        vec![lic.clone()],
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        splice_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(map_error_to_exit_code(&splice_err), 62);

    // 2. External model-card over-claim blocked -> DomainMismatch (exit 54).
    let rcpt_a = make_valid_v08_receipt("rcpt_a", cand_a);
    let pkg_root = Digest::hash_domain("pkg_root", b"ext_card");
    let ext_err = F12ReleaseIndex::build_and_verify(
        cand_a,
        &[F12IndexEntry {
            key: F12MatrixKey {
                model_rev: "ds41-flash-1214".to_string(),
                edit_rev: 0,
                package_root_digest: pkg_root,
                codec_id: "tv.ds_ih4_swar_v1".to_string(),
                residency_mode: ResidencyMode::B,
                device_target: "apple-m5-max-128gb".to_string(),
                context_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
                concurrency_slots: 4,
                branch_capabilities: vec!["tv.engram.pages.v1".to_string()],
            },
            profile: "R3".to_string(),
            release_scope: ReleaseScope::Production,
            receipt_id: "rcpt_a".to_string(),
            candidate_sha256: cand_a,
            evidence_origin: EvidenceOrigin::ExternalModelCard,
            delta_nll_ci95_ub: 0.01,
            code_exec_drop_pp: 0.1,
            rollback_target_digest: Some(pkg_root),
        }],
        std::slice::from_ref(&rcpt_a),
        vec![RollbackAnchor {
            anchor_id: "anc".to_string(),
            package_root_digest: pkg_root,
            verified_cold_start: true,
        }],
    )
    .unwrap_err();
    assert_eq!(ext_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(map_error_to_exit_code(&ext_err), 54);

    // 3. Host path leak in release reference blocked -> ClosureIncomplete (exit 58).
    let host_err = EvidenceAuditBundle::audit_and_seal(
        cand_a,
        "/Users/secret/release/leak",
        vec![rcpt_a],
        full_ablation_archives(),
        vec![lic],
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(
        host_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(map_error_to_exit_code(&host_err), 58);
}

#[test]
fn t_q49_pos() {
    let src_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0_usize;
    for ent in fs::read_dir(&src_dir).unwrap() {
        let p = ent.unwrap().path();
        if p.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let content = fs::read_to_string(&p).unwrap();
        let ceiling = if name.starts_with("quant_cli") {
            1_400
        } else if name == "lib.rs" {
            1_600
        } else {
            2_000
        };
        audit_source_hygiene(&name, &content, ceiling).unwrap();
        checked += 1;
    }
    assert!(
        checked >= 6,
        "expected to audit all cli-core Rust source files"
    );
}

#[test]
fn t_q49_neg() {
    // 1. Exceeding 2,000-line ceiling MUST fail with BlockGeometry (exit 52).
    let mut over_lines = String::new();
    for i in 0..2_001 {
        over_lines.push_str(&format!("// line {i}\n"));
    }
    let line_err = audit_source_hygiene("too_big.rs", &over_lines, 2_000).unwrap_err();
    assert_eq!(line_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(map_error_to_exit_code(&line_err), 52);

    // 2. CRLF (`\r\n`) line endings MUST fail with BlockGeometry (exit 52).
    let crlf_err = audit_source_hygiene("windows_crlf.rs", "fn main() {}\r\n", 2_000).unwrap_err();
    assert_eq!(crlf_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(map_error_to_exit_code(&crlf_err), 52);
}

#[test]
fn t_q52_pos() {
    let cap_path = repo_root_dir().join("docs/CAPABILITIES.json");
    let raw = fs::read_to_string(&cap_path).unwrap();

    // 1. Repo's real `docs/CAPABILITIES.json` passes audit honestly with zero fabricated receipts.
    audit_capabilities_against_receipts(&raw, &[]).unwrap();

    // 2. Also verify a `hardware_measured` quant claim passes ONLY when backed by a valid PASS hardware receipt.
    let promoted = raw.replace(
        "\"verified_level\": \"unit_verified\",\n      \"notes\": \"Full 13-crate unified quantization stack",
        "\"verified_level\": \"hardware_measured\",\n      \"notes\": \"Full 13-crate unified quantization stack",
    );
    let cand = Digest::hash_domain("cand", b"q52_hw_pass");
    let valid_hw_receipt = make_valid_v08_receipt("rcpt_v08_hw", cand);
    audit_capabilities_against_receipts(&promoted, &[valid_hw_receipt]).unwrap();
}

#[test]
fn t_q52_neg() {
    let cap_path = repo_root_dir().join("docs/CAPABILITIES.json");
    let raw = fs::read_to_string(&cap_path).unwrap();

    // 1. Flipping `train_lora_or_sft_direct_on_gguf` away from `unsupported` MUST be rejected (exit 59)!
    let tampered_gguf = raw.replace(
        "\"operation\": \"train_lora_or_sft_direct_on_gguf\",\n      \"format\": \"GGUF\",\n      \"actual_backend\": \"none\",\n      \"artifact_kind\": \"unsupported\",\n      \"loadable_by\": [],\n      \"verified_level\": \"unsupported\"",
        "\"operation\": \"train_lora_or_sft_direct_on_gguf\",\n      \"format\": \"GGUF\",\n      \"actual_backend\": \"cuda\",\n      \"artifact_kind\": \"tv-lora-v2\",\n      \"loadable_by\": [\"tv-train\"],\n      \"verified_level\": \"unit_verified\"",
    );
    assert_ne!(tampered_gguf, raw);
    let gguf_err = audit_capabilities_against_receipts(&tampered_gguf, &[]).unwrap_err();
    assert_eq!(
        gguf_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(map_error_to_exit_code(&gguf_err), 59);

    // 2. Fabricating `hardware_measured` on unified quantization WITHOUT matching PASS receipt MUST fail (exit 58)!
    let fabricated_hw = raw.replace(
        "\"verified_level\": \"unit_verified\",\n      \"notes\": \"Full 13-crate unified quantization stack",
        "\"verified_level\": \"hardware_measured\",\n      \"notes\": \"Full 13-crate unified quantization stack",
    );
    assert_ne!(fabricated_hw, raw);
    let fab_err = audit_capabilities_against_receipts(&fabricated_hw, &[]).unwrap_err();
    assert_eq!(
        fab_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(map_error_to_exit_code(&fab_err), 58);

    // 3. Backing a `hardware_measured` claim with a BLOCKED receipt MUST ALSO fail (exit 58)!
    let cand = Digest::hash_domain("cand", b"q52_blocked");
    let mut blocked_rcpt = make_valid_v08_receipt("rcpt_blocked", cand);
    blocked_rcpt.status = ReceiptStatus::Blocked;
    blocked_rcpt.blocked_reason = Some("target GPU absent".to_string());
    let blk_err = audit_capabilities_against_receipts(&fabricated_hw, &[blocked_rcpt]).unwrap_err();
    assert_eq!(
        blk_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(map_error_to_exit_code(&blk_err), 58);
}
