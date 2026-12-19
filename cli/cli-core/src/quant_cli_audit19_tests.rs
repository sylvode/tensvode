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

    // Q02 empty-layer guard: pruning the last remaining experts MUST fail closed!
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

#[test]
fn audit19_q07_rollback_invalidates_stale_staged_candidate_in_cli_state() {
    let base = fresh_test_dir("audit19_q07");
    let hf_a = base.join("hf_a");
    let hf_b = base.join("hf_b");
    write_synthetic_ds41_snapshot(&hf_a);
    write_synthetic_ds41_snapshot(&hf_b);
    let pkg_a = base.join("pkg_a");
    let pkg_b = base.join("pkg_b");
    let state = base.join("lifecycle_state.json");
    execute_tv_cli(&sv(&[
        "tv", "quant", "build",
        "--source", hf_a.to_str().unwrap(),
        "--preserve-source",
        "--out", pkg_a.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    execute_tv_cli(&sv(&[
        "tv", "quant", "build",
        "--source", hf_b.to_str().unwrap(),
        "--preserve-source",
        "--out", pkg_b.to_str().unwrap(),
        "--offline",
    ])).unwrap();

    // Stage & activate A -> gen 1
    execute_tv_cli(&sv(&[
        "tv", "quant", "stage",
        "--package", pkg_a.to_str().unwrap(),
        "--domain", "prod",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    execute_tv_cli(&sv(&[
        "tv", "quant", "activate",
        "--domain", "prod",
        "--expect-generation", "0",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();

    // Stage & activate B -> gen 2
    execute_tv_cli(&sv(&[
        "tv", "quant", "stage",
        "--package", pkg_b.to_str().unwrap(),
        "--domain", "prod",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    execute_tv_cli(&sv(&[
        "tv", "quant", "activate",
        "--domain", "prod",
        "--expect-generation", "1",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();

    // Stage B again on gen 2, then rollback to A (gen 3) -> staged B MUST be invalidated!
    execute_tv_cli(&sv(&[
        "tv", "quant", "stage",
        "--package", pkg_b.to_str().unwrap(),
        "--domain", "prod",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();
    execute_tv_cli(&sv(&[
        "tv", "quant", "rollback",
        "--domain", "prod",
        "--expect-generation", "2",
        "--state", state.to_str().unwrap(),
        "--offline",
    ])).unwrap();

    // Activating at gen 3 WITHOUT a fresh stage MUST fail closed (`Q07`)!
    let stale_err = execute_tv_cli(&sv(&[
        "tv", "quant", "activate",
        "--domain", "prod",
        "--expect-generation", "3",
        "--state", state.to_str().unwrap(),
        "--offline",
    ]))
    .unwrap_err();
    assert_eq!(
        stale_err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict),
        "Q07: stale staged candidate must be rejected after rollback"
    );
    let _ = fs::remove_dir_all(&base);
}
