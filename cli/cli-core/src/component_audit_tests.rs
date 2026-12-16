//! Independent regression tests for TV-R3-89C8C4A counterexamples covering `TV-01`, `TV-05`,
//! `TV-15`, and `TV-20`.

use super::*;

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for ent in fs::read_dir(src).unwrap() {
        let ent = ent.unwrap();
        let sp = ent.path();
        let dp = dst.join(ent.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp);
        } else {
            fs::copy(&sp, &dp).unwrap();
        }
    }
}

fn prepare_parent_profile_selection(base: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    let parent_dir = base.join("parent");
    let parent_gguf = build_test_qwen4_gguf(&parent_dir, 2, 32, 16, 8, 2, 16, 0.0);
    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"calibration","domains":["code"],"samples":[{"domain":"code","tokens":[1,2,3,4]}]}"#,
    )
    .unwrap();
    let prof_path = base.join("profile.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        parent_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        prof_path.to_str().unwrap(),
    ]))
    .unwrap();
    let con_path = base.join("constraints.json");
    fs::write(
        &con_path,
        r#"{"target_experts":4,"k":2,"protected":[0,2],"seed":42}"#,
    )
    .unwrap();
    let sel_path = base.join("selection.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_path.to_str().unwrap(),
        "--constraints",
        con_path.to_str().unwrap(),
        "--out",
        sel_path.to_str().unwrap(),
    ]))
    .unwrap();
    (parent_dir, parent_gguf, split_path, prof_path, sel_path)
}

#[test]
fn tv_01_profile_select_extract_apply_undo_reconstruct_and_nonempty_dir_guards() {
    let base = std::env::temp_dir().join(format!("tv_01_r3_guards_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (parent_dir, parent_gguf, split_path, prof_path, sel_path) =
        prepare_parent_profile_selection(&base);
    let orig_parent_bytes = fs::read(&parent_gguf).unwrap();
    let orig_prof_bytes = fs::read(&prof_path).unwrap();
    let con_path = base.join("constraints.json");
    let orig_con_bytes = fs::read(&con_path).unwrap();

    // 1. TV-01: `profile --out` pointing to parent model.gguf, inside input dir, hardlink, or symlink MUST fail!
    for bad_out in [
        parent_gguf.clone(),
        parent_dir.join("nested_profile.json"),
        split_path.clone(),
    ] {
        let err = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            parent_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            bad_out.to_str().unwrap(),
        ]))
        .unwrap_err();
        assert!(
            matches!(err, CoreError::ArtifactVerify(_)),
            "profile --out {} must fail with ArtifactVerify, got {err:?}",
            bad_out.display()
        );
        assert_eq!(fs::read(&parent_gguf).unwrap(), orig_parent_bytes);
    }

    #[cfg(unix)]
    {
        let hl_out = base.join("profile_hardlink.json");
        fs::hard_link(&parent_gguf, &hl_out).unwrap();
        let sym_out = base.join("profile_symlink.json");
        std::os::unix::fs::symlink(&parent_gguf, &sym_out).unwrap();

        for (label, bad_out) in [("hardlink", &hl_out), ("symlink", &sym_out)] {
            let err = execute_tv_cli(&sv(&[
                "tv",
                "component",
                "profile",
                "--input",
                parent_dir.to_str().unwrap(),
                "--split",
                split_path.to_str().unwrap(),
                "--out",
                bad_out.to_str().unwrap(),
            ]))
            .unwrap_err();
            assert!(
                matches!(err, CoreError::ArtifactVerify(_)),
                "profile --out {label} must be rejected, got {err:?}"
            );
            assert_eq!(
                fs::read(&parent_gguf).unwrap(),
                orig_parent_bytes,
                "parent GGUF bytes must remain 100% untouched after {label} rejection"
            );
        }

        // Single-file input: sibling file succeeds, direct/hardlink/symlink to input file fail!
        let single_sibling = parent_dir.join("single_profile_ok.json");
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "component",
                "profile",
                "--input",
                parent_gguf.to_str().unwrap(),
                "--split",
                split_path.to_str().unwrap(),
                "--out",
                single_sibling.to_str().unwrap(),
            ]))
            .is_ok()
        );
        fs::remove_file(&single_sibling).unwrap();
        for bad_out in [&parent_gguf, &hl_out, &sym_out] {
            assert!(
                execute_tv_cli(&sv(&[
                    "tv",
                    "component",
                    "profile",
                    "--input",
                    parent_gguf.to_str().unwrap(),
                    "--split",
                    split_path.to_str().unwrap(),
                    "--out",
                    bad_out.to_str().unwrap(),
                ]))
                .is_err()
            );
            assert_eq!(fs::read(&parent_gguf).unwrap(), orig_parent_bytes);
        }

        // 2. TV-01: `select --out` aliasing profile or constraints (direct, hardlink, symlink) MUST fail!
        let hl_prof = base.join("hl_prof.json");
        fs::hard_link(&prof_path, &hl_prof).unwrap();
        let sym_con = base.join("sym_con.json");
        std::os::unix::fs::symlink(&con_path, &sym_con).unwrap();
        for bad_out in [&prof_path, &con_path, &hl_prof, &sym_con] {
            assert!(
                execute_tv_cli(&sv(&[
                    "tv",
                    "component",
                    "select",
                    "--profile",
                    prof_path.to_str().unwrap(),
                    "--constraints",
                    con_path.to_str().unwrap(),
                    "--out",
                    bad_out.to_str().unwrap(),
                ]))
                .is_err()
            );
            assert_eq!(fs::read(&prof_path).unwrap(), orig_prof_bytes);
            assert_eq!(fs::read(&con_path).unwrap(), orig_con_bytes);
        }
    }

    // 3. TV-01: `materialize --out` onto an existing NON-EMPTY target directory (NO fault injection!)
    //    MUST fail with OUTPUT_DIR_NOT_EMPTY and preserve ALL prior & unrelated files untouched!
    let nonempty_dst = base.join("nonempty_target");
    let other_dir = base.join("other_parent");
    let other_gguf = build_test_qwen4_gguf(&other_dir, 2, 32, 16, 8, 2, 16, 0.03);
    fs::create_dir_all(&nonempty_dst).unwrap();
    fs::copy(&other_gguf, nonempty_dst.join("model.gguf")).unwrap();
    let note_path = nonempty_dst.join("other-note.txt");
    fs::write(&note_path, b"temporary sentinel for data retention").unwrap();
    let prior_model_bytes = fs::read(nonempty_dst.join("model.gguf")).unwrap();

    let err_nonempty = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel_path.to_str().unwrap(),
        "--out",
        nonempty_dst.to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(
        err_nonempty.to_string().contains("OUTPUT_DIR_NOT_EMPTY"),
        "expected OUTPUT_DIR_NOT_EMPTY, got {err_nonempty:?}"
    );
    assert_eq!(
        fs::read(nonempty_dst.join("model.gguf")).unwrap(),
        prior_model_bytes,
        "existing model.gguf in non-empty target dir must remain untouched"
    );
    assert_eq!(
        fs::read(&note_path).unwrap(),
        b"temporary sentinel for data retention",
        "unrelated user note in non-empty target dir must remain untouched"
    );

    // 4. TV-01: `extract` onto non-empty target dir MUST fail with OUTPUT_DIR_NOT_EMPTY!
    let err_ext = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel_path.to_str().unwrap(),
        "--out",
        nonempty_dst.to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(err_ext.to_string().contains("OUTPUT_DIR_NOT_EMPTY"));
    assert_eq!(
        fs::read(&note_path).unwrap(),
        b"temporary sentinel for data retention"
    );

    // 5. TV-01: `materialize` into a pre-created STRICTLY EMPTY directory succeeds cleanly!
    let empty_dst = base.join("empty_target");
    fs::create_dir_all(&empty_dst).unwrap();
    let mat_ok = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel_path.to_str().unwrap(),
        "--out",
        empty_dst.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(mat_ok.contains("\"status\":\"materialized\""));

    // 6. TV-01: `reconstruct` onto non-empty dir or child bundle alias MUST fail!
    let err_recon_nonempty =
        reconstruct_parent_from_self_contained_patch(&empty_dst, &nonempty_dst).unwrap_err();
    assert!(
        err_recon_nonempty
            .to_string()
            .contains("OUTPUT_DIR_NOT_EMPTY")
    );
    assert_eq!(
        fs::read(&note_path).unwrap(),
        b"temporary sentinel for data retention"
    );
    assert!(reconstruct_parent_from_self_contained_patch(&empty_dst, &empty_dst).is_err());
    assert!(
        reconstruct_parent_from_self_contained_patch(&empty_dst, &empty_dst.join("model.gguf"))
            .is_err()
    );

    // 7. TV-01: `compose apply` and `compose undo` reject non-empty target directories!
    let edits_path = base.join("edits.json");
    fs::write(
        &edits_path,
        r#"{"operation_id":"op-tv01","ops":[{"kind":"attach_observer","id":"obs_1","site":"epilogue.post_mix_norm","max_single_bytes":65536}]}"#,
    )
    .unwrap();
    let err_apply = execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "apply",
        "--input",
        "tier0",
        "--edits",
        edits_path.to_str().unwrap(),
        "--out",
        nonempty_dst.to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(err_apply.to_string().contains("OUTPUT_DIR_NOT_EMPTY"));

    let edited_dir = base.join("edited_ok");
    execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "apply",
        "--input",
        "tier0",
        "--edits",
        edits_path.to_str().unwrap(),
        "--out",
        edited_dir.to_str().unwrap(),
    ]))
    .unwrap();
    // Undo into input edited_dir or nonempty_dst must both fail!
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "undo",
            "--input",
            edited_dir.to_str().unwrap(),
            "--inverse",
            edited_dir.join("inverse.json").to_str().unwrap(),
            "--out",
            edited_dir.to_str().unwrap(),
        ]))
        .is_err()
    );
    let err_undo = execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "undo",
        "--input",
        edited_dir.to_str().unwrap(),
        "--inverse",
        edited_dir.join("inverse.json").to_str().unwrap(),
        "--out",
        nonempty_dst.to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(err_undo.to_string().contains("OUTPUT_DIR_NOT_EMPTY"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_05_companion_manifest_delete_and_cross_bundle_swap_rejected() {
    let base = std::env::temp_dir().join(format!("tv_05_r3_companions_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (parent_dir, _, _, prof_path, sel4_path) = prepare_parent_profile_selection(&base);

    let con2_path = base.join("con2.json");
    fs::write(
        &con2_path,
        r#"{"target_experts":2,"k":2,"protected":[6,7],"seed":42}"#,
    )
    .unwrap();
    let sel2_path = base.join("sel2.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_path.to_str().unwrap(),
        "--constraints",
        con2_path.to_str().unwrap(),
        "--out",
        sel2_path.to_str().unwrap(),
    ]))
    .unwrap();

    let ext4 = base.join("e4");
    let ext2 = base.join("e2");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel4_path.to_str().unwrap(),
        "--out",
        ext4.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel2_path.to_str().unwrap(),
        "--out",
        ext2.to_str().unwrap(),
    ]))
    .unwrap();

    let good4 = base.join("good4");
    let good2 = base.join("good2");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--component",
        ext4.to_str().unwrap(),
        "--out",
        good4.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--component",
        ext2.to_str().unwrap(),
        "--out",
        good2.to_str().unwrap(),
    ]))
    .unwrap();

    // Intact 4-expert and 2-expert bundles verify with companion digests bound in bundle_sha256.
    let v4 = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            good4.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .unwrap(),
    )
    .unwrap();
    let v2 = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            good2.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .unwrap(),
    )
    .unwrap();
    assert_ne!(v4.get("bundle_sha256"), v2.get("bundle_sha256"));
    assert_ne!(v4.get("surgery_map_sha256"), v2.get("surgery_map_sha256"));
    assert_ne!(
        v4.get("component_manifest_sha256"),
        v2.get("component_manifest_sha256")
    );
    let rw_man =
        parse_json_doc(&fs::read_to_string(good4.join("rewrite_manifest.json")).unwrap()).unwrap();
    assert!(
        rw_man
            .get("surgery_map_sha256")
            .and_then(DocValue::as_str)
            .is_some()
    );
    assert!(
        rw_man
            .get("component_manifest_sha256")
            .and_then(DocValue::as_str)
            .is_some()
    );
    let req_files: Vec<&str> = rw_man
        .get("required_files")
        .and_then(DocValue::as_array)
        .unwrap()
        .iter()
        .filter_map(DocValue::as_str)
        .collect();
    assert!(req_files.contains(&"surgery_map.json"));
    assert!(req_files.contains(&"component_manifest.json"));
    assert!(req_files.contains(&"inverse_patch.json"));
    assert!(req_files.contains(&"inverse_removed_experts.bin"));

    // 1. Deleting surgery_map.json or component_manifest.json MUST fail verify!
    for fname in ["surgery_map.json", "component_manifest.json"] {
        let copy = base.join(format!("del_{fname}"));
        copy_dir_recursive(&good4, &copy);
        fs::remove_file(copy.join(fname)).unwrap();
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "compose",
                "verify",
                "--bundle",
                copy.to_str().unwrap(),
                "--isolate-parent",
            ]))
            .is_err(),
            "deleting {fname} MUST fail tv compose verify"
        );
    }

    // 2. Swapping surgery_map.json or component_manifest.json from 2-expert bundle MUST fail verify!
    for (fname, sha_key) in [
        ("surgery_map.json", "surgery_map_sha256"),
        ("component_manifest.json", "component_manifest_sha256"),
    ] {
        // 2a. Raw file swap (without editing rewrite_manifest.json).
        let copy_raw = base.join(format!("swap_raw_{fname}"));
        copy_dir_recursive(&good4, &copy_raw);
        fs::copy(ext2.join(fname), copy_raw.join(fname)).unwrap();
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "compose",
                "verify",
                "--bundle",
                copy_raw.to_str().unwrap(),
                "--isolate-parent",
            ]))
            .is_err(),
            "swapping {fname} with 2-expert file MUST fail tv compose verify"
        );

        // 2b. Even if attacker ALSO updates rewrite_manifest.json digest to match swapped file,
        //     internal semantic verification MUST STILL reject it!
        let copy_rehash = base.join(format!("swap_rehash_{fname}"));
        copy_dir_recursive(&copy_raw, &copy_rehash);
        let new_sha = sha256_hex(&fs::read(copy_rehash.join(fname)).unwrap());
        let mut man_tbl = match parse_json_doc(
            &fs::read_to_string(copy_rehash.join("rewrite_manifest.json")).unwrap(),
        )
        .unwrap()
        {
            DocValue::Table(t) => t,
            _ => panic!("expected table"),
        };
        man_tbl.insert(sha_key.to_string(), DocValue::Str(new_sha));
        fs::write(
            copy_rehash.join("rewrite_manifest.json"),
            format!("{}\n", DocValue::Table(man_tbl).to_canonical_json()),
        )
        .unwrap();
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "compose",
                "verify",
                "--bundle",
                copy_rehash.to_str().unwrap(),
                "--isolate-parent",
            ]))
            .is_err(),
            "swapping {fname} even with recomputed {sha_key} MUST fail semantic verification"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_15_incomplete_or_duplicate_inverse_patch_rejected_and_padded_roundtrip() {
    let base = std::env::temp_dir().join(format!("tv_15_r3_inverse_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (parent_dir, parent_gguf, split_path, _, sel_path) =
        prepare_parent_profile_selection(&base);

    let good = base.join("good");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel_path.to_str().unwrap(),
        "--out",
        good.to_str().unwrap(),
    ]))
    .unwrap();

    // Helper: mutate inverse_patch.json AND recompute rewrite_manifest.json's inverse_patch_sha256!
    let write_mutated_patch = |case_dir: &Path, patch_doc: DocValue| {
        let raw = format!("{}\n", patch_doc.to_canonical_json());
        let new_sha = sha256_hex(raw.as_bytes());
        fs::write(case_dir.join("inverse_patch.json"), &raw).unwrap();
        let mut man_tbl = match parse_json_doc(
            &fs::read_to_string(case_dir.join("rewrite_manifest.json")).unwrap(),
        )
        .unwrap()
        {
            DocValue::Table(t) => t,
            _ => panic!("expected table"),
        };
        man_tbl.insert("inverse_patch_sha256".to_string(), DocValue::Str(new_sha));
        fs::write(
            case_dir.join("rewrite_manifest.json"),
            format!("{}\n", DocValue::Table(man_tbl).to_canonical_json()),
        )
        .unwrap();
    };

    // 1. missing_expert (recomputed inverse_patch_sha256) -> BOTH verify AND reconstruct FAIL!
    let miss_exp = base.join("missing_expert");
    copy_dir_recursive(&good, &miss_exp);
    let mut p_tbl =
        match parse_json_doc(&fs::read_to_string(miss_exp.join("inverse_patch.json")).unwrap())
            .unwrap()
        {
            DocValue::Table(t) => t,
            _ => panic!("expected table"),
        };
    if let Some(DocValue::Array(slabs)) = p_tbl.get_mut("deleted_slabs") {
        if let Some(DocValue::Table(first)) = slabs.first_mut() {
            if let Some(DocValue::Array(des)) = first.get_mut("deleted_experts") {
                des.pop();
            }
        }
    }
    write_mutated_patch(&miss_exp, DocValue::Table(p_tbl));
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            miss_exp.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .is_err(),
        "missing_expert with recomputed SHA MUST fail tv compose verify"
    );
    let recon_miss_exp = base.join("recon_miss_exp");
    assert!(
        reconstruct_parent_from_self_contained_patch(&miss_exp, &recon_miss_exp).is_err(),
        "missing_expert MUST fail reconstruct"
    );
    assert!(!recon_miss_exp.exists());

    // 2. missing_tensor (recomputed inverse_patch_sha256) -> BOTH verify AND reconstruct FAIL!
    let miss_ten = base.join("missing_tensor");
    copy_dir_recursive(&good, &miss_ten);
    let mut p_tbl =
        match parse_json_doc(&fs::read_to_string(miss_ten.join("inverse_patch.json")).unwrap())
            .unwrap()
        {
            DocValue::Table(t) => t,
            _ => panic!("expected table"),
        };
    if let Some(DocValue::Array(slabs)) = p_tbl.get_mut("deleted_slabs") {
        slabs.pop();
    }
    write_mutated_patch(&miss_ten, DocValue::Table(p_tbl));
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            miss_ten.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .is_err(),
        "missing_tensor with recomputed SHA MUST fail tv compose verify"
    );
    let recon_miss_ten = base.join("recon_miss_ten");
    assert!(
        reconstruct_parent_from_self_contained_patch(&miss_ten, &recon_miss_ten).is_err(),
        "missing_tensor MUST fail reconstruct"
    );
    assert!(!recon_miss_ten.exists());

    // 3. duplicate_expert and duplicate_tensor -> BOTH verify AND reconstruct FAIL!
    for dup_kind in ["duplicate_expert", "duplicate_tensor"] {
        let dup_dir = base.join(dup_kind);
        copy_dir_recursive(&good, &dup_dir);
        let mut p_tbl =
            match parse_json_doc(&fs::read_to_string(dup_dir.join("inverse_patch.json")).unwrap())
                .unwrap()
            {
                DocValue::Table(t) => t,
                _ => panic!("expected table"),
            };
        if let Some(DocValue::Array(slabs)) = p_tbl.get_mut("deleted_slabs") {
            if dup_kind == "duplicate_tensor" {
                let clone = slabs[0].clone();
                slabs.push(clone);
            } else if let Some(DocValue::Table(first)) = slabs.first_mut() {
                if let Some(DocValue::Array(des)) = first.get_mut("deleted_experts") {
                    let clone = des[0].clone();
                    des.push(clone);
                }
            }
        }
        write_mutated_patch(&dup_dir, DocValue::Table(p_tbl));
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "compose",
                "verify",
                "--bundle",
                dup_dir.to_str().unwrap(),
                "--isolate-parent",
            ]))
            .is_err(),
            "{dup_kind} MUST fail verify"
        );
        assert!(
            reconstruct_parent_from_self_contained_patch(
                &dup_dir,
                &base.join(format!("recon_{dup_kind}"))
            )
            .is_err(),
            "{dup_kind} MUST fail reconstruct"
        );
    }

    // 4. Padded parent GGUF (+32 trailing zero bytes) -> exact byte restore + strict reload!
    let padded_dir = base.join("padded_parent");
    fs::create_dir_all(&padded_dir).unwrap();
    let mut padded_bytes = fs::read(&parent_gguf).unwrap();
    let unpadded_len = padded_bytes.len();
    padded_bytes.extend_from_slice(&[0_u8; 32]);
    let padded_len = padded_bytes.len();
    fs::write(padded_dir.join("model.gguf"), &padded_bytes).unwrap();

    let pad_prof = base.join("pad_prof.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        padded_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        pad_prof.to_str().unwrap(),
    ]))
    .unwrap();
    let pad_sel = base.join("pad_sel.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        pad_prof.to_str().unwrap(),
        "--constraints",
        base.join("constraints.json").to_str().unwrap(),
        "--out",
        pad_sel.to_str().unwrap(),
    ]))
    .unwrap();
    let pad_child = base.join("pad_child");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        padded_dir.to_str().unwrap(),
        "--selection",
        pad_sel.to_str().unwrap(),
        "--out",
        pad_child.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "verify",
        "--bundle",
        pad_child.to_str().unwrap(),
        "--isolate-parent",
    ]))
    .unwrap();

    // Check recorded padding & digests in inverse_patch.json!
    let pad_inv =
        parse_json_doc(&fs::read_to_string(pad_child.join("inverse_patch.json")).unwrap()).unwrap();
    assert_eq!(
        pad_inv
            .get("parent_file_bytes")
            .and_then(DocValue::as_usize),
        Some(padded_len)
    );
    assert_eq!(
        pad_inv
            .get("parent_trailing_pad_bytes")
            .and_then(DocValue::as_usize),
        Some(32)
    );
    assert!(
        pad_inv
            .get("parent_file_sha256")
            .and_then(DocValue::as_str)
            .is_some()
    );
    assert!(
        pad_inv
            .get("parent_tensor_payload_sha256")
            .and_then(DocValue::as_str)
            .is_some()
    );

    // Reconstruct via API AND CLI: exact 32-byte trailing pad restored!
    let pad_restored = base.join("pad_restored");
    let recon = reconstruct_parent_from_self_contained_patch(&pad_child, &pad_restored).unwrap();
    assert!(recon.strict_reload_verified);
    assert!(recon.file_bytes_exact_match);
    assert!(recon.tensor_payload_exact_match);
    assert_eq!(recon.orig_expert_count, 8);
    let restored_bytes = fs::read(pad_restored.join("model.gguf")).unwrap();
    assert_eq!(restored_bytes.len(), padded_len);
    assert_eq!(restored_bytes, padded_bytes);

    let cli_recon_dir = base.join("pad_restored_cli");
    let cli_recon = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "component",
            "reconstruct",
            "--bundle",
            pad_child.to_str().unwrap(),
            "--out",
            cli_recon_dir.to_str().unwrap(),
        ]))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        cli_recon
            .get("file_bytes_exact_match")
            .and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        cli_recon
            .get("tensor_payload_exact_match")
            .and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        cli_recon
            .get("strict_reload_verified")
            .and_then(DocValue::as_bool),
        Some(true)
    );

    // 5. Separate reporting of file_bytes_exact_match (false) vs tensor_payload_exact_match (true)
    //    when trailing padding is omitted from restoration while tensor payload matches bit-exact.
    let pad_no_tail = base.join("pad_child_no_tail");
    copy_dir_recursive(&pad_child, &pad_no_tail);
    let mut np_tbl =
        match parse_json_doc(&fs::read_to_string(pad_no_tail.join("inverse_patch.json")).unwrap())
            .unwrap()
        {
            DocValue::Table(t) => t,
            _ => panic!("expected table"),
        };
    if let Some(DocValue::Array(ps_arr)) = np_tbl.get_mut("parent_shards") {
        if let Some(DocValue::Table(ps0)) = ps_arr.first_mut() {
            ps0.insert("parent_trailing_pad_bytes".to_string(), DocValue::Int(0));
        }
    }
    write_mutated_patch(&pad_no_tail, DocValue::Table(np_tbl));
    let recon_no_tail_dir = base.join("recon_no_tail");
    let recon_nt =
        reconstruct_parent_from_self_contained_patch(&pad_no_tail, &recon_no_tail_dir).unwrap();
    assert!(recon_nt.strict_reload_verified);
    assert!(
        recon_nt.tensor_payload_exact_match,
        "effective tensor payload must still match exact"
    );
    assert!(
        !recon_nt.file_bytes_exact_match,
        "file_bytes_exact_match must be false when trailing 32-byte pad is absent"
    );
    assert_eq!(
        fs::read(recon_no_tail_dir.join("model.gguf"))
            .unwrap()
            .len(),
        unpadded_len
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_20_legacy_profile_readonly_and_missing_or_duplicate_layer_rejected() {
    let base = std::env::temp_dir().join(format!("tv_20_r3_legacy_layers_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let (parent_dir, _, _, prof_path, sel_path) = prepare_parent_profile_selection(&base);
    let con_path = base.join("constraints.json");

    // Verify new profiles & selections record expected_routed_layers = [0, 1].
    let prof_doc = parse_json_doc(&fs::read_to_string(&prof_path).unwrap()).unwrap();
    let prof_erl: Vec<usize> = prof_doc
        .get("expected_routed_layers")
        .and_then(DocValue::as_array)
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap())
        .collect();
    assert_eq!(prof_erl, vec![0, 1]);
    let sel_doc = parse_json_doc(&fs::read_to_string(&sel_path).unwrap()).unwrap();
    let sel_erl: Vec<usize> = sel_doc
        .get("expected_routed_layers")
        .and_then(DocValue::as_array)
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap())
        .collect();
    assert_eq!(sel_erl, vec![0, 1]);

    // 1. Exact legacy 753a5a0 profile (missing provenance, synthetic, production_eligible, status)
    //    MUST default to read-only and be REJECTED by `tv component select`!
    let legacy_753 = base.join("legacy_753a5a0.json");
    fs::write(
        &legacy_753,
        r#"{"action_plan_digest":"25ead22f8a629570c342054ea7eee551f9314602bbba4a34333529d016350b15","architecture":"qwen3_moe","baseline_context_tokens":1048576,"expert_count":8,"expert_used_count":2,"family":"qwen3_moe","main_layers":1,"parent_digest":"ae7ca8439dbf16ece8e164ba842701cc62e1e13505b2706b030b49be05e3504e","profiles":[{"domain":"code","experts":{"1":{"hit_count":1,"mean_routing_weight":0.48521,"weighted_residual_contrib":0.48521},"3":{"hit_count":1,"mean_routing_weight":0.51479,"weighted_residual_contrib":0.51479}},"layer":0,"status":"observed","top_k":2,"valid_tokens":1}],"route_conservation_verified":true,"schema":"tv-component-profile/v1","total_tokens_profiled":1}"#,
    )
    .unwrap();
    let err_leg = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        legacy_753.to_str().unwrap(),
        "--constraints",
        con_path.to_str().unwrap(),
        "--out",
        base.join("out_leg.json").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(
        err_leg.to_string().contains("LEGACY_PROFILE_READ_ONLY"),
        "legacy 753a5a0 profile must be rejected as read-only, got {err_leg:?}"
    );

    // 2. Stripped Qwen4 profile (popping provenance, synthetic, production_eligible) -> REJECTED!
    let mut stripped_tbl = match prof_doc.clone() {
        DocValue::Table(t) => t,
        _ => panic!("expected table"),
    };
    stripped_tbl.remove("provenance");
    stripped_tbl.remove("synthetic");
    stripped_tbl.remove("production_eligible");
    let stripped_path = base.join("prior_generation.json");
    fs::write(
        &stripped_path,
        DocValue::Table(stripped_tbl).to_canonical_json(),
    )
    .unwrap();
    let err_prior = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        stripped_path.to_str().unwrap(),
        "--constraints",
        con_path.to_str().unwrap(),
        "--out",
        base.join("out_prior.json").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(err_prior.to_string().contains("LEGACY_PROFILE_READ_ONLY"));

    // 3. Unverified provenance string -> REJECTED!
    let mut bad_prov_tbl = match prof_doc.clone() {
        DocValue::Table(t) => t,
        _ => panic!("expected table"),
    };
    bad_prov_tbl.insert(
        "provenance".to_string(),
        DocValue::Str("legacy_heuristic_v0".to_string()),
    );
    let bad_prov_path = base.join("bad_prov.json");
    fs::write(
        &bad_prov_path,
        DocValue::Table(bad_prov_tbl).to_canonical_json(),
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "select",
            "--profile",
            bad_prov_path.to_str().unwrap(),
            "--constraints",
            con_path.to_str().unwrap(),
            "--out",
            base.join("out_bad_prov.json").to_str().unwrap(),
        ]))
        .is_err()
    );

    // 4. Missing layer 1 in 2-layer Qwen4 profile -> MUST fail PROFILE_LAYER_MISSING
    //    (NEVER silently synthesize [0, 1, 2, 3] for missing layer 1)!
    let mut miss_layer_tbl = match prof_doc.clone() {
        DocValue::Table(t) => t,
        _ => panic!("expected table"),
    };
    if let Some(DocValue::Array(rows)) = miss_layer_tbl.get_mut("profiles") {
        rows.retain(|r| r.get("layer").and_then(DocValue::as_usize) == Some(0));
    }
    let miss_layer_path = base.join("missing_layer.json");
    fs::write(
        &miss_layer_path,
        DocValue::Table(miss_layer_tbl).to_canonical_json(),
    )
    .unwrap();
    let err_ml = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        miss_layer_path.to_str().unwrap(),
        "--constraints",
        con_path.to_str().unwrap(),
        "--out",
        base.join("out_ml.json").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(
        err_ml.to_string().contains("PROFILE_LAYER_MISSING"),
        "missing layer 1 must fail with PROFILE_LAYER_MISSING, got {err_ml:?}"
    );
    assert!(!base.join("out_ml.json").exists());

    // 5. Duplicate layer row in profile -> MUST fail PROFILE_LAYER_DUPLICATE!
    let mut dup_layer_tbl = match prof_doc.clone() {
        DocValue::Table(t) => t,
        _ => panic!("expected table"),
    };
    if let Some(DocValue::Array(rows)) = dup_layer_tbl.get_mut("profiles") {
        let first = rows[0].clone();
        rows.push(first);
    }
    let dup_layer_path = base.join("dup_layer.json");
    fs::write(
        &dup_layer_path,
        DocValue::Table(dup_layer_tbl).to_canonical_json(),
    )
    .unwrap();
    let err_dup = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        dup_layer_path.to_str().unwrap(),
        "--constraints",
        con_path.to_str().unwrap(),
        "--out",
        base.join("out_dup.json").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(err_dup.to_string().contains("PROFILE_LAYER_DUPLICATE"));

    // 6. Legacy selection missing provenance/production_eligible -> REJECTED by extract & materialize!
    let mut leg_sel_tbl = match sel_doc {
        DocValue::Table(t) => t,
        _ => panic!("expected table"),
    };
    leg_sel_tbl.remove("provenance");
    leg_sel_tbl.remove("production_eligible");
    let leg_sel_path = base.join("legacy_sel.json");
    fs::write(
        &leg_sel_path,
        DocValue::Table(leg_sel_tbl).to_canonical_json(),
    )
    .unwrap();
    let err_mat_leg = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        leg_sel_path.to_str().unwrap(),
        "--out",
        base.join("mat_leg_fail").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(
        err_mat_leg
            .to_string()
            .contains("LEGACY_SELECTION_READ_ONLY"),
        "legacy selection must be rejected by materialize, got {err_mat_leg:?}"
    );
    assert!(!base.join("mat_leg_fail").exists());

    let _ = fs::remove_dir_all(&base);
}
