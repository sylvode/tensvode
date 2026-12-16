//! Comprehensive unit & regression tests for `tv component` and `tv compose {apply,undo,verify}`
//! covering `TV-01`, `TV-03`, `TV-05`, `TV-14`, `TV-15`, and `TV-20`.

use super::*;
use crate::execute_tv_cli;

fn sv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &[usize], Vec<f32>)]) {
    let mut hdr = String::from("{");
    let mut payload = Vec::new();
    for (idx, (name, shape, vals)) in tensors.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{start},{}]}}",
            payload.len()
        ));
    }
    hdr.push('}');
    let hb = hdr.as_bytes();
    let mut st = (hb.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hb);
    st.extend_from_slice(&payload);
    fs::write(path, st).unwrap();
}

fn write_minimal_hf_tokenizer(dir: &Path, vocab_size: usize) {
    let vocab: Vec<String> = (0..vocab_size).map(|i| format!("\"t{i}\":{i}")).collect();
    fs::write(
        dir.join("tokenizer.json"),
        format!(
            "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
            vocab.join(",")
        ),
    )
    .unwrap();
}

/// Builds a complete 1-layer SafeTensors fixture passing `TV-19` `auto_adapt_model_path` for any
/// of the 5 non-Qwen4 MoE families (`qwen3_moe`, `mixtral`, `deepseek_v3`, `inkling2`, `nemotron_h`).
fn build_complete_st_moe_fixture(dir: &Path, family: &str, negate_gate: bool) {
    fs::create_dir_all(dir).unwrap();
    let h = 16_usize;
    let v = 16_usize;
    let e = 8_usize;
    let ffn = 8_usize;
    let q_out = 16_usize;
    let kv_out = 8_usize;
    write_minimal_hf_tokenizer(dir, v);

    let zeros = |n: usize| vec![0.0_f32; n];
    let ones = |n: usize| vec![1.0_f32; n];
    let gate_sign = if negate_gate { -1.0_f32 } else { 1.0_f32 };
    let mut gate_w = Vec::with_capacity(e * h);
    for exp in 0..e {
        for _ in 0..h {
            gate_w.push(gate_sign * (exp as f32 + 1.0));
        }
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    match family {
        "qwen3_moe" | "inkling2" => {
            let model_type = if family == "qwen3_moe" {
                "qwen3_moe"
            } else {
                "inkling2"
            };
            fs::write(
                dir.join("config.json"),
                format!(
                    r#"{{"model_type":"{model_type}","hidden_size":{h},"num_hidden_layers":1,"vocab_size":{v},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"num_experts":{e},"num_experts_per_tok":2,"tie_word_embeddings":true}}"#
                ),
            )
            .unwrap();
            tensors.push(("model.embed_tokens.weight".into(), vec![v, h], ones(v * h)));
            tensors.push(("model.norm.weight".into(), vec![h], ones(h)));
            tensors.push((
                "model.layers.0.input_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.self_attn.q_proj.weight".into(),
                vec![q_out, h],
                zeros(q_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.k_proj.weight".into(),
                vec![kv_out, h],
                zeros(kv_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.v_proj.weight".into(),
                vec![kv_out, h],
                zeros(kv_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![h, q_out],
                zeros(h * q_out),
            ));
            tensors.push(("model.layers.0.mlp.gate.weight".into(), vec![e, h], gate_w));
            for exp in 0..e {
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.gate_proj.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.up_proj.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.down_proj.weight"),
                    vec![h, ffn],
                    zeros(h * ffn),
                ));
            }
        }
        "mixtral" => {
            fs::write(
                dir.join("config.json"),
                format!(
                    r#"{{"model_type":"mixtral","hidden_size":{h},"num_hidden_layers":1,"vocab_size":{v},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"num_local_experts":{e},"num_experts_per_tok":2,"tie_word_embeddings":true}}"#
                ),
            )
            .unwrap();
            tensors.push(("model.embed_tokens.weight".into(), vec![v, h], ones(v * h)));
            tensors.push(("model.norm.weight".into(), vec![h], ones(h)));
            tensors.push((
                "model.layers.0.input_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.self_attn.q_proj.weight".into(),
                vec![q_out, h],
                zeros(q_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.k_proj.weight".into(),
                vec![kv_out, h],
                zeros(kv_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.v_proj.weight".into(),
                vec![kv_out, h],
                zeros(kv_out * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![h, q_out],
                zeros(h * q_out),
            ));
            tensors.push((
                "model.layers.0.block_sparse_moe.gate.weight".into(),
                vec![e, h],
                gate_w,
            ));
            for exp in 0..e {
                tensors.push((
                    format!("model.layers.0.block_sparse_moe.experts.{exp}.w1.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.block_sparse_moe.experts.{exp}.w3.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.block_sparse_moe.experts.{exp}.w2.weight"),
                    vec![h, ffn],
                    zeros(h * ffn),
                ));
            }
        }
        "deepseek_v3" => {
            fs::write(
                dir.join("config.json"),
                format!(
                    r#"{{"model_type":"deepseek_v3","hidden_size":{h},"num_hidden_layers":1,"vocab_size":{v},"num_attention_heads":4,"num_key_value_heads":4,"n_routed_experts":{e},"num_experts_per_tok":2,"first_k_dense_replace":0,"tie_word_embeddings":true}}"#
                ),
            )
            .unwrap();
            tensors.push(("model.embed_tokens.weight".into(), vec![v, h], ones(v * h)));
            tensors.push(("model.norm.weight".into(), vec![h], ones(h)));
            tensors.push((
                "model.layers.0.input_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![h],
                ones(h),
            ));
            tensors.push((
                "model.layers.0.self_attn.q_a_proj.weight".into(),
                vec![8, h],
                zeros(8 * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.q_b_proj.weight".into(),
                vec![q_out, 8],
                zeros(q_out * 8),
            ));
            tensors.push((
                "model.layers.0.self_attn.kv_a_proj_with_mqa.weight".into(),
                vec![8, h],
                zeros(8 * h),
            ));
            tensors.push((
                "model.layers.0.self_attn.kv_b_proj.weight".into(),
                vec![q_out, 8],
                zeros(q_out * 8),
            ));
            tensors.push((
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![h, q_out],
                zeros(h * q_out),
            ));
            tensors.push(("model.layers.0.mlp.gate.weight".into(), vec![e, h], gate_w));
            for exp in 0..e {
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.gate_proj.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.up_proj.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("model.layers.0.mlp.experts.{exp}.down_proj.weight"),
                    vec![h, ffn],
                    zeros(h * ffn),
                ));
            }
        }
        "nemotron_h" => {
            fs::write(
                dir.join("config.json"),
                format!(
                    r#"{{"model_type":"nemotron_h","hidden_size":{h},"num_hidden_layers":2,"vocab_size":{v},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"n_routed_experts":{e},"num_experts_per_tok":2,"hybrid_override_pattern":"ME","tie_word_embeddings":true}}"#
                ),
            )
            .unwrap();
            tensors.push(("backbone.embeddings.weight".into(), vec![v, h], ones(v * h)));
            tensors.push(("backbone.norm_f.weight".into(), vec![h], ones(h)));
            // Layer 0: Mamba2
            tensors.push(("backbone.layers.0.norm.weight".into(), vec![h], ones(h)));
            tensors.push((
                "backbone.layers.0.mixer.in_proj.weight".into(),
                vec![32, h],
                zeros(32 * h),
            ));
            tensors.push((
                "backbone.layers.0.mixer.out_proj.weight".into(),
                vec![h, 16],
                zeros(h * 16),
            ));
            tensors.push(("backbone.layers.0.mixer.A_log".into(), vec![4], ones(4)));
            // Layer 1: Latent MoE
            tensors.push(("backbone.layers.1.norm.weight".into(), vec![h], ones(h)));
            tensors.push((
                "backbone.layers.1.mixer.gate.weight".into(),
                vec![e, h],
                gate_w,
            ));
            for exp in 0..e {
                tensors.push((
                    format!("backbone.layers.1.mixer.experts.{exp}.up_proj.weight"),
                    vec![ffn, h],
                    zeros(ffn * h),
                ));
                tensors.push((
                    format!("backbone.layers.1.mixer.experts.{exp}.down_proj.weight"),
                    vec![h, ffn],
                    zeros(h * ffn),
                ));
            }
        }
        other => panic!("unexpected family {other}"),
    }
    let refs: Vec<(&str, &[usize], Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.clone()))
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs);
}

#[test]
fn tv_component_profile_select_extract_materialize_and_isolated_verify_e2e() {
    let base = std::env::temp_dir().join(format!("tv_comp_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let parent_dir = base.join("parent");
    let parent_gguf = build_test_qwen4_gguf(&parent_dir, 2, 32, 16, 8, 2, 16, 0.0);
    let (_, orig_parent_sha) = content_sha256_with_sidecar(&parent_gguf).unwrap();

    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"calibration","domains":["code","math","unsampled_sec"],"samples":[{"domain":"code","tokens":[1,2,3,4]},{"domain":"math","tokens":[5,6,7]}]}"#,
    )
    .unwrap();
    let profile_path = base.join("profile.json");
    let prof_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        parent_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        profile_path.to_str().unwrap(),
    ]))
    .unwrap();
    let prof_doc = parse_json_doc(&prof_out).unwrap();
    assert_eq!(
        prof_doc
            .get("route_conservation_verified")
            .and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        prof_doc.get("provenance").and_then(DocValue::as_str),
        Some("observed_stateful_forward")
    );
    assert!(matches!(prof_doc.get("latency_ms"), Some(DocValue::Null)));
    assert!(prof_out.contains("\"status\":\"unknown\""));

    let constraints_path = base.join("constraints.json");
    fs::write(
        &constraints_path,
        r#"{"target_experts":4,"k":2,"protected":[0,2],"seed":42}"#,
    )
    .unwrap();
    let selection_path = base.join("selection.json");
    let sel_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        profile_path.to_str().unwrap(),
        "--constraints",
        constraints_path.to_str().unwrap(),
        "--out",
        selection_path.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(sel_out.contains("\"target_experts\":4"));
    assert!(sel_out.contains("\"tie_break\":\"original_id\""));

    let extract_dir = base.join("extracted");
    let ext_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        selection_path.to_str().unwrap(),
        "--out",
        extract_dir.to_str().unwrap(),
    ]))
    .unwrap();
    let ext_doc = parse_json_doc(&ext_out).unwrap();
    assert_eq!(
        ext_doc.get("standalone").and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        ext_doc.get("license").and_then(DocValue::as_str),
        Some("unknown")
    );
    assert_eq!(
        ext_doc.get("license_verified").and_then(DocValue::as_bool),
        Some(false)
    );

    let child_dir = base.join("child");
    let mat_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--component",
        extract_dir.to_str().unwrap(),
        "--out",
        child_dir.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(mat_out.contains("\"isolated_reload_verified\":true"));
    assert!(mat_out.contains("\"logical_parity_verified\":true"));
    assert!(mat_out.contains("\"new_expert_count\":4"));

    // Delete parent directory completely and verify isolated child reload with parent_reads == 0
    // AND self_contained reversibility verified!
    fs::remove_dir_all(&parent_dir).unwrap();
    let receipt_path = base.join("reload_receipt.json");
    let ver_out = execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "verify",
        "--bundle",
        child_dir.to_str().unwrap(),
        "--isolate-parent",
        "--receipt",
        receipt_path.to_str().unwrap(),
    ]))
    .unwrap();
    let ver_doc = parse_json_doc(&ver_out).unwrap();
    assert_eq!(
        ver_doc.get("parent_reads").and_then(DocValue::as_usize),
        Some(0)
    );
    assert_eq!(
        ver_doc.get("status").and_then(DocValue::as_str),
        Some("verified")
    );
    assert_eq!(
        ver_doc.get("reversible").and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        ver_doc
            .get("reversibility_status")
            .and_then(DocValue::as_str),
        Some("verified_self_contained")
    );
    assert!(receipt_path.is_file());

    // TV-15: Reconstruct parent bit-exact from self_contained child bundle AFTER parent deletion!
    let recon_gguf = base.join("reconstructed_parent.gguf");
    let recon = reconstruct_parent_from_self_contained_patch(&child_dir, &recon_gguf).unwrap();
    assert_eq!(recon.orig_expert_count, 8);
    let (_, recon_sha) = content_sha256_with_sidecar(&recon_gguf).unwrap();
    assert_eq!(
        recon_sha, orig_parent_sha,
        "reconstructed parent GGUF MUST match original parent bit-exact!"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_01_output_overlap_symlink_hardlink_existing_target_and_midwrite_fault_safety() {
    let base = std::env::temp_dir().join(format!("tv_01_safety_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let parent_dir = base.join("parent");
    let parent_gguf = build_test_qwen4_gguf(&parent_dir, 2, 32, 16, 8, 2, 16, 0.0);
    let (orig_len, orig_sha) = content_sha256_with_sidecar(&parent_gguf).unwrap();

    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"cal","domains":["code"],"samples":[{"domain":"code","tokens":[1,2]}]}"#,
    )
    .unwrap();
    let prof_path = base.join("prof.json");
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
    let con_path = base.join("con.json");
    fs::write(
        &con_path,
        r#"{"target_experts":4,"k":2,"protected":[0],"seed":7}"#,
    )
    .unwrap();
    let sel_path = base.join("sel.json");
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

    // 1. Same directory (--out == input_dir) -> fails BEFORE write, source untouched!
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_dir.to_str().unwrap(),
            "--selection",
            sel_path.to_str().unwrap(),
            "--out",
            parent_dir.to_str().unwrap(),
        ]))
        .is_err()
    );
    assert_eq!(
        content_sha256_with_sidecar(&parent_gguf).unwrap(),
        (orig_len, orig_sha.clone())
    );

    // 2. Relative alias (--out parent/../parent) -> fails BEFORE write!
    let rel_alias = parent_dir.join("..").join("parent");
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_dir.to_str().unwrap(),
            "--selection",
            sel_path.to_str().unwrap(),
            "--out",
            rel_alias.to_str().unwrap(),
        ]))
        .is_err()
    );
    assert_eq!(
        content_sha256_with_sidecar(&parent_gguf).unwrap(),
        (orig_len, orig_sha.clone())
    );

    // 3. Symlink to input directory -> fails BEFORE write!
    #[cfg(unix)]
    {
        let sym_dir = base.join("parent_symlink");
        std::os::unix::fs::symlink(&parent_dir, &sym_dir).unwrap();
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "component",
                "materialize",
                "--input",
                parent_dir.to_str().unwrap(),
                "--selection",
                sel_path.to_str().unwrap(),
                "--out",
                sym_dir.to_str().unwrap(),
            ]))
            .is_err()
        );
        assert_eq!(
            content_sha256_with_sidecar(&parent_gguf).unwrap(),
            (orig_len, orig_sha.clone())
        );

        // 4. Hardlink alias to input shard inside distinct target directory -> fails BEFORE write!
        let hl_dir = base.join("hardlink_target");
        fs::create_dir_all(&hl_dir).unwrap();
        fs::hard_link(&parent_gguf, hl_dir.join("model.gguf")).unwrap();
        assert!(
            execute_tv_cli(&sv(&[
                "tv",
                "component",
                "materialize",
                "--input",
                parent_dir.to_str().unwrap(),
                "--selection",
                sel_path.to_str().unwrap(),
                "--out",
                hl_dir.to_str().unwrap(),
            ]))
            .is_err()
        );
        assert_eq!(
            content_sha256_with_sidecar(&parent_gguf).unwrap(),
            (orig_len, orig_sha.clone())
        );
    }

    // 5. Existing target directory with prior files -> preserved untouched on failure!
    let existing_dir = base.join("existing_target");
    fs::create_dir_all(&existing_dir).unwrap();
    let sentinel = existing_dir.join("prior_child.bin");
    fs::write(&sentinel, b"DO_NOT_OVERWRITE_ME").unwrap();
    let sentinel_sha = content_sha256_with_sidecar(&sentinel).unwrap();
    let err = materialize_component_internal(
        parent_dir.to_str().unwrap(),
        None,
        Some(sel_path.to_str().unwrap()),
        existing_dir.to_str().unwrap(),
        ComponentInverseMode::SelfContained,
        Some(1024), // Inject mid-write I/O fault after 1 KiB!
    );
    assert!(err.is_err(), "mid-write fault must fail");
    assert_eq!(
        content_sha256_with_sidecar(&sentinel).unwrap(),
        sentinel_sha,
        "existing target prior files must remain 100% untouched on failure"
    );
    assert!(
        !existing_dir.join("rewrite_manifest.json").exists(),
        "must not leave partial or fake complete child inside existing target"
    );
    assert_eq!(
        content_sha256_with_sidecar(&parent_gguf).unwrap(),
        (orig_len, orig_sha.clone())
    );

    // 6. Mid-write I/O fault on non-existent target -> zero partial child & no leftover staging dir!
    let fresh_target = base.join("fresh_fault_target");
    assert!(
        materialize_component_internal(
            parent_dir.to_str().unwrap(),
            None,
            Some(sel_path.to_str().unwrap()),
            fresh_target.to_str().unwrap(),
            ComponentInverseMode::SelfContained,
            Some(512),
        )
        .is_err()
    );
    assert!(
        !fresh_target.exists(),
        "failed materialize must not create target"
    );
    let leftover_stages: Vec<_> = fs::read_dir(&base)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tv_stage_"))
        .collect();
    assert!(
        leftover_stages.is_empty(),
        "staging directory must be cleaned up on failure"
    );
    assert_eq!(
        content_sha256_with_sidecar(&parent_gguf).unwrap(),
        (orig_len, orig_sha)
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_05_binding_parent_selection_manifest_distinctness_and_real_license() {
    let base = std::env::temp_dir().join(format!("tv_05_binding_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let parent_a = base.join("parent_a");
    let parent_b = base.join("parent_b");
    let parent_mit = base.join("parent_mit");
    let _ = build_test_qwen4_gguf(&parent_a, 2, 32, 16, 8, 2, 16, 0.0);
    let _ = build_test_qwen4_gguf(&parent_b, 2, 32, 16, 8, 2, 16, 0.05);
    let mit_spec = TestQwen4Spec {
        license: Some("MIT".to_string()),
        ..TestQwen4Spec::default()
    };
    let _ = build_test_qwen4_gguf_custom(&parent_mit, &mit_spec);

    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"cal","domains":["code"],"samples":[{"domain":"code","tokens":[1,2,3]}]}"#,
    )
    .unwrap();
    let prof_a = base.join("prof_a.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        parent_a.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        prof_a.to_str().unwrap(),
    ]))
    .unwrap();

    // Select 4 experts vs 2 experts on parent_a -> MUST produce DIFFERENT extract manifests!
    let con4 = base.join("con4.json");
    let con2 = base.join("con2.json");
    fs::write(
        &con4,
        r#"{"target_experts":4,"k":2,"protected":[0],"seed":42}"#,
    )
    .unwrap();
    fs::write(
        &con2,
        r#"{"target_experts":2,"k":2,"protected":[0],"seed":42}"#,
    )
    .unwrap();
    let sel4 = base.join("sel4.json");
    let sel2 = base.join("sel2.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_a.to_str().unwrap(),
        "--constraints",
        con4.to_str().unwrap(),
        "--out",
        sel4.to_str().unwrap(),
    ]))
    .unwrap();
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_a.to_str().unwrap(),
        "--constraints",
        con2.to_str().unwrap(),
        "--out",
        sel2.to_str().unwrap(),
    ]))
    .unwrap();

    let ext4_dir = base.join("ext4");
    let ext2_dir = base.join("ext2");
    let ext4_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_a.to_str().unwrap(),
        "--selection",
        sel4.to_str().unwrap(),
        "--out",
        ext4_dir.to_str().unwrap(),
    ]))
    .unwrap();
    let ext2_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_a.to_str().unwrap(),
        "--selection",
        sel2.to_str().unwrap(),
        "--out",
        ext2_dir.to_str().unwrap(),
    ]))
    .unwrap();
    let d4 = parse_json_doc(&ext4_out).unwrap();
    let d2 = parse_json_doc(&ext2_out).unwrap();
    assert_ne!(
        d4.get("manifest_sha256"),
        d2.get("manifest_sha256"),
        "retaining 4 vs 2 experts MUST produce distinct manifest_sha256"
    );
    assert_ne!(
        d4.get("cut_digest"),
        d2.get("cut_digest"),
        "retaining 4 vs 2 experts MUST produce distinct cut_digest"
    );
    assert_ne!(
        d4.get("component_id"),
        d2.get("component_id"),
        "retaining 4 vs 2 experts MUST produce distinct component_id"
    );
    // Model without license metadata MUST emit license="unknown", NEVER "Apache-2.0"!
    assert_eq!(
        d4.get("license").and_then(DocValue::as_str),
        Some("unknown")
    );
    assert_eq!(
        d4.get("license_verified").and_then(DocValue::as_bool),
        Some(false)
    );
    let cm4_raw = fs::read_to_string(ext4_dir.join("component_manifest.json")).unwrap();
    assert!(!cm4_raw.to_ascii_lowercase().contains("apache-2.0"));
    assert!(cm4_raw.contains("\"license\":\"unknown\""));

    // Model WITH real general.license="MIT" emits license="MIT", license_verified=true.
    let prof_mit = base.join("prof_mit.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        parent_mit.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        prof_mit.to_str().unwrap(),
    ]))
    .unwrap();
    let sel_mit = base.join("sel_mit.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_mit.to_str().unwrap(),
        "--constraints",
        con4.to_str().unwrap(),
        "--out",
        sel_mit.to_str().unwrap(),
    ]))
    .unwrap();
    let ext_mit_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "extract",
        "--input",
        parent_mit.to_str().unwrap(),
        "--selection",
        sel_mit.to_str().unwrap(),
        "--out",
        base.join("ext_mit").to_str().unwrap(),
    ]))
    .unwrap();
    let d_mit = parse_json_doc(&ext_mit_out).unwrap();
    assert_eq!(d_mit.get("license").and_then(DocValue::as_str), Some("MIT"));
    assert_eq!(
        d_mit.get("license_verified").and_then(DocValue::as_bool),
        Some(true)
    );

    // Negative cases: swapped parent, missing layer, duplicate ID, wrong old_to_new, mismatched protected!
    // 1. Swapped parent (parent_b with parent_a selection):
    let bad_out = base.join("should_not_exist_swap");
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_b.to_str().unwrap(),
            "--selection",
            sel4.to_str().unwrap(),
            "--out",
            bad_out.to_str().unwrap(),
        ]))
        .is_err()
    );
    assert!(!bad_out.exists());

    let sel4_doc = parse_json_doc(&fs::read_to_string(&sel4).unwrap()).unwrap();
    let parent_a_digest = sel4_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .unwrap();

    // 2. Missing layer 1:
    let bad_missing = base.join("sel_missing_layer.json");
    fs::write(
        &bad_missing,
        format!(
            r#"{{"provenance":"observed_stateful_forward","production_eligible":true,"synthetic":false,"expected_routed_layers":[0,1],"parent_digest":"{parent_a_digest}","e_original":8,"k":2,"target_experts":4,"protected":[0],"layers":{{"0":{{"new_to_old":[0,1,2,3],"old_to_new":[0,1,2,3,-1,-1,-1,-1],"protected":[0]}}}}}}"#
        ),
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_a.to_str().unwrap(),
            "--selection",
            bad_missing.to_str().unwrap(),
            "--out",
            base.join("bad_miss").to_str().unwrap(),
        ]))
        .is_err()
    );

    // 3. Duplicate ID in new_to_old:
    let bad_dup = base.join("sel_dup.json");
    fs::write(
        &bad_dup,
        format!(
            r#"{{"provenance":"observed_stateful_forward","production_eligible":true,"synthetic":false,"expected_routed_layers":[0,1],"parent_digest":"{parent_a_digest}","e_original":8,"k":2,"target_experts":4,"protected":[0],"layers":{{"0":{{"new_to_old":[0,0,2,3],"old_to_new":[0,-1,2,3,-1,-1,-1,-1],"protected":[0]}},"1":{{"new_to_old":[0,1,2,3],"old_to_new":[0,1,2,3,-1,-1,-1,-1],"protected":[0]}}}}}}"#
        ),
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_a.to_str().unwrap(),
            "--selection",
            bad_dup.to_str().unwrap(),
            "--out",
            base.join("bad_dup").to_str().unwrap(),
        ]))
        .is_err()
    );

    // 4. Wrong old_to_new inverse:
    let bad_inv = base.join("sel_bad_inv.json");
    fs::write(
        &bad_inv,
        format!(
            r#"{{"provenance":"observed_stateful_forward","production_eligible":true,"synthetic":false,"expected_routed_layers":[0,1],"parent_digest":"{parent_a_digest}","e_original":8,"k":2,"target_experts":4,"protected":[0],"layers":{{"0":{{"new_to_old":[0,1,2,3],"old_to_new":[1,0,2,3,-1,-1,-1,-1],"protected":[0]}},"1":{{"new_to_old":[0,1,2,3],"old_to_new":[0,1,2,3,-1,-1,-1,-1],"protected":[0]}}}}}}"#
        ),
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_a.to_str().unwrap(),
            "--selection",
            bad_inv.to_str().unwrap(),
            "--out",
            base.join("bad_inv").to_str().unwrap(),
        ]))
        .is_err()
    );

    // 5. Mismatched protected set (layer protected != top protected AND protected pruned):
    let bad_prot = base.join("sel_bad_prot.json");
    fs::write(
        &bad_prot,
        format!(
            r#"{{"provenance":"observed_stateful_forward","production_eligible":true,"synthetic":false,"expected_routed_layers":[0,1],"parent_digest":"{parent_a_digest}","e_original":8,"k":2,"target_experts":4,"protected":[7],"layers":{{"0":{{"new_to_old":[0,1,2,3],"old_to_new":[0,1,2,3,-1,-1,-1,-1],"protected":[0]}},"1":{{"new_to_old":[0,1,2,3],"old_to_new":[0,1,2,3,-1,-1,-1,-1],"protected":[0]}}}}}}"#
        ),
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_a.to_str().unwrap(),
            "--selection",
            bad_prot.to_str().unwrap(),
            "--out",
            base.join("bad_prot").to_str().unwrap(),
        ]))
        .is_err()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_15_inverse_modes_missing_patch_rejection_and_bit_exact_reconstruction() {
    let base = std::env::temp_dir().join(format!("tv_15_inverse_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let parent_dir = base.join("parent");
    let parent_gguf = build_test_qwen4_gguf(&parent_dir, 2, 32, 16, 8, 2, 16, 0.0);
    let orig_parent_bytes = fs::read(&parent_gguf).unwrap();

    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"cal","domains":["code"],"samples":[{"domain":"code","tokens":[1,2]}]}"#,
    )
    .unwrap();
    let prof = base.join("prof.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        parent_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        prof.to_str().unwrap(),
    ]))
    .unwrap();
    let con = base.join("con.json");
    fs::write(
        &con,
        r#"{"target_experts":4,"k":2,"protected":[0,1],"seed":11}"#,
    )
    .unwrap();
    let sel = base.join("sel.json");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof.to_str().unwrap(),
        "--constraints",
        con.to_str().unwrap(),
        "--out",
        sel.to_str().unwrap(),
    ]))
    .unwrap();

    // Mode 1: self_contained -> verify succeeds, deleting inverse_patch.json FAILS verify,
    // and reconstruct_parent_from_self_contained_patch restores exact parent bytes!
    let sc_dir = base.join("child_self_contained");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel.to_str().unwrap(),
        "--out",
        sc_dir.to_str().unwrap(),
        "--inverse-mode",
        "self_contained",
    ]))
    .unwrap();
    let ver_sc = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            sc_dir.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        ver_sc.get("reversible").and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        ver_sc
            .get("reversibility_status")
            .and_then(DocValue::as_str),
        Some("verified_self_contained")
    );

    let recon_dir = base.join("reconstructed_dir");
    let recon_sum = reconstruct_parent_from_self_contained_patch(&sc_dir, &recon_dir).unwrap();
    assert_eq!(recon_sum.shards_reconstructed, 1);
    let recon_bytes = fs::read(recon_dir.join("model.gguf")).unwrap();
    assert_eq!(
        recon_bytes, orig_parent_bytes,
        "self_contained reconstruction MUST match original parent GGUF byte-for-byte!"
    );

    // Tampering inverse_removed_experts.bin (flip 1 byte) MUST fail verify AND reconstruction!
    let bin_path = sc_dir.join("inverse_removed_experts.bin");
    let orig_bin = fs::read(&bin_path).unwrap();
    let mut tampered_bin = orig_bin.clone();
    tampered_bin[0] ^= 0xff;
    fs::write(&bin_path, &tampered_bin).unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            sc_dir.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .is_err(),
        "tampering inverse_removed_experts.bin must fail verify"
    );
    assert!(
        reconstruct_parent_from_self_contained_patch(&sc_dir, &base.join("fail_tampered_recon"))
            .is_err()
    );
    fs::write(&bin_path, &orig_bin).unwrap();

    // Deleting inverse_patch.json when declared MUST fail `compose verify --isolate-parent`!
    fs::remove_file(sc_dir.join("inverse_patch.json")).unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            sc_dir.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .is_err(),
        "deleting declared inverse_patch.json must fail verify"
    );

    // Mode 2: parent_dependent -> --isolate-parent explicitly reports unrecoverable!
    let pd_dir = base.join("child_parent_dep");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel.to_str().unwrap(),
        "--out",
        pd_dir.to_str().unwrap(),
        "--inverse-mode",
        "parent_dependent",
    ]))
    .unwrap();
    let ver_pd = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            pd_dir.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        ver_pd.get("reversible").and_then(DocValue::as_bool),
        Some(false)
    );
    assert_eq!(
        ver_pd
            .get("reversibility_status")
            .and_then(DocValue::as_str),
        Some("unrecoverable_parent_inaccessible")
    );
    assert!(
        reconstruct_parent_from_self_contained_patch(&pd_dir, &base.join("fail_recon")).is_err()
    );

    // Mode 3: inference_only -> explicitly reports irreversible_inference_only!
    let io_dir = base.join("child_infer_only");
    execute_tv_cli(&sv(&[
        "tv",
        "component",
        "materialize",
        "--input",
        parent_dir.to_str().unwrap(),
        "--selection",
        sel.to_str().unwrap(),
        "--out",
        io_dir.to_str().unwrap(),
        "--inverse-mode",
        "inference_only",
    ]))
    .unwrap();
    let ver_io = parse_json_doc(
        &execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            io_dir.to_str().unwrap(),
            "--isolate-parent",
        ]))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        ver_io.get("reversible").and_then(DocValue::as_bool),
        Some(false)
    );
    assert_eq!(
        ver_io
            .get("reversibility_status")
            .and_then(DocValue::as_str),
        Some("irreversible_inference_only")
    );
    // Bundle digests differ across inverse modes!
    assert_ne!(ver_sc.get("bundle_sha256"), ver_io.get("bundle_sha256"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_03_qwen4_f32_layer2_and_f16_distinct_routing_match_real_forward() {
    let base = std::env::temp_dir().join(format!("tv_03_real_routing_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    let h = 32_usize;
    let ffn = 16_usize;
    let e = 8_usize;
    let vocab = 16_usize;

    // 1. F32 2-layer model where raw token embedding would score [0, 1] on layer 1,
    //    but layer-0 expert residual shifts hidden state so ACTUAL layer-1 forward routes to [6, 7]!
    let mut emb = vec![0.0_f32; h * vocab];
    for t in 0..vocab {
        for d in 0..h {
            emb[t * h + d] = if d < h / 2 { 1.0 } else { -0.5 };
        }
    }
    // Layer 0 router selects [0, 1], and Layer 0 down projection injects large +20.0 into dims h/2..h.
    let mut router_l0 = vec![0.0_f32; h * e];
    for exp in 0..e {
        for d in 0..h {
            router_l0[exp * h + d] = if exp <= 1 { 1.0 } else { -1.0 };
        }
    }
    let mut gate_l0 = vec![0.0_f32; h * ffn * e];
    let mut up_l0 = vec![0.0_f32; h * ffn * e];
    for exp in 0..e {
        for out_d in 0..ffn {
            for in_d in 0..(h / 2) {
                gate_l0[exp * (h * ffn) + out_d * h + in_d] = 0.5;
                up_l0[exp * (h * ffn) + out_d * h + in_d] = 0.5;
            }
        }
    }
    let mut down_l0 = vec![0.0_f32; ffn * h * e];
    for exp in 0..e {
        for out_d in (h / 2)..h {
            for in_d in 0..ffn {
                down_l0[exp * (ffn * h) + out_d * ffn + in_d] = 2.0;
            }
        }
    }
    // Layer 1 router: experts [0, 1] dot positively with first half & negatively with second half;
    // experts [6, 7] dot strongly positively with second half!
    // On raw token embedding (+1 first half, -0.5 second half) -> [0, 1] wins;
    // After layer 0 pushes second half huge positive -> [6, 7] wins!
    let mut router_l1 = vec![0.0_f32; h * e];
    for exp in 0..e {
        for d in 0..h {
            router_l1[exp * h + d] = if exp <= 1 {
                if d < h / 2 { 1.0 } else { -1.0 }
            } else if exp >= 6 {
                if d < h / 2 { -0.5 } else { 2.0 }
            } else {
                -5.0
            };
        }
    }
    let mut router_overrides = BTreeMap::new();
    router_overrides.insert(0, router_l0);
    router_overrides.insert(1, router_l1);
    let mut gate_overrides = BTreeMap::new();
    gate_overrides.insert(0, gate_l0);
    let mut up_overrides = BTreeMap::new();
    up_overrides.insert(0, up_l0);
    let mut down_overrides = BTreeMap::new();
    down_overrides.insert(0, down_l0);

    let f32_dir = base.join("qwen4_f32_l2");
    let _ = build_test_qwen4_gguf_custom(
        &f32_dir,
        &TestQwen4Spec {
            main_layers: 2,
            hidden_dim: h,
            ffn_dim: ffn,
            expert_count: e,
            top_k: 2,
            vocab_size: vocab,
            tensor_ggml_type: GGML_TYPE_F32,
            token_embd_override: Some(emb),
            layer_router_overrides: router_overrides,
            layer_expert_gate_overrides: gate_overrides,
            layer_expert_up_overrides: up_overrides,
            layer_expert_down_overrides: down_overrides,
            ..TestQwen4Spec::default()
        },
    );

    // Confirm ground truth directly via stateful CPU session!
    let eng_f32 =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(&f32_dir, Qwen4MemoryMode::FullResident)
            .unwrap();
    let mut sess = eng_f32.new_stateful_cpu_session().unwrap();
    let gt0 = sess.step_token_observed(TokenId(1), 0, false).unwrap();
    let mut gt_l1 = gt0.layer_routes[1].expert_ids.clone();
    gt_l1.sort_unstable();
    assert_eq!(
        gt_l1,
        vec![6, 7],
        "ground truth layer 1 must route to [6, 7]"
    );

    let split_path = base.join("split.json");
    fs::write(
        &split_path,
        r#"{"data_domain":"cal","domains":["code","math"],"samples":[{"domain":"code","tokens":[1,2]},{"domain":"math","tokens":[3,4]}]}"#,
    )
    .unwrap();
    let prof_f32 = base.join("prof_f32.json");
    let prof_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        f32_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        prof_f32.to_str().unwrap(),
    ]))
    .unwrap();
    let prof_doc = parse_json_doc(&prof_out).unwrap();
    assert_eq!(
        prof_doc
            .get("route_conservation_verified")
            .and_then(DocValue::as_bool),
        Some(true)
    );
    assert!(matches!(prof_doc.get("latency_ms"), Some(DocValue::Null)));
    // Verify exact route conservation: sum(hits) == valid_tokens * top_k per (layer, domain)!
    for row in prof_doc
        .get("profiles")
        .and_then(DocValue::as_array)
        .unwrap()
    {
        if row.get("status").and_then(DocValue::as_str) == Some("observed") {
            let vt = row
                .get("valid_tokens")
                .and_then(DocValue::as_usize)
                .unwrap();
            let tk = row.get("top_k").and_then(DocValue::as_usize).unwrap();
            let hits: usize = row
                .get("experts")
                .and_then(DocValue::as_table)
                .unwrap()
                .values()
                .map(|ev| {
                    assert!(matches!(ev.get("latency_ms"), Some(DocValue::Null)));
                    ev.get("hit_count").and_then(DocValue::as_usize).unwrap()
                })
                .sum();
            assert_eq!(
                hits,
                vt * tk,
                "route conservation sum(hits) == valid_tokens * k violated"
            );
        }
    }
    let con2 = base.join("con2.json");
    fs::write(
        &con2,
        r#"{"target_experts":2,"k":2,"protected":[],"seed":1}"#,
    )
    .unwrap();
    let sel_f32 = base.join("sel_f32.json");
    let sel_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        prof_f32.to_str().unwrap(),
        "--constraints",
        con2.to_str().unwrap(),
        "--out",
        sel_f32.to_str().unwrap(),
    ]))
    .unwrap();
    let sel_doc = parse_json_doc(&sel_out).unwrap();
    let l1_kept: Vec<usize> = sel_doc
        .get("layers")
        .and_then(|l| l.get("1"))
        .and_then(|l1| l1.get("new_to_old"))
        .and_then(DocValue::as_array)
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap())
        .collect();
    assert_eq!(
        l1_kept,
        vec![6, 7],
        "CLI profile -> select MUST retain actual forward layer-1 experts [6, 7] (not [0, 1])"
    );

    // 2. Two distinct F16 Qwen4 fixtures with reference routing [0, 1] vs [2, 3]:
    //    CLI profile MUST match [0, 1] vs [2, 3] (NEVER synthetic fallback [6, 7])!
    let make_f16_fixture = |dir: &Path, winners: [usize; 2]| {
        let mut r = vec![0.0_f32; h * e];
        for exp in 0..e {
            for d in 0..h {
                r[exp * h + d] = if exp == winners[0] || exp == winners[1] {
                    2.0
                } else {
                    -2.0
                };
            }
        }
        let mut rmap = BTreeMap::new();
        rmap.insert(0, r);
        build_test_qwen4_gguf_custom(
            dir,
            &TestQwen4Spec {
                main_layers: 1,
                hidden_dim: h,
                ffn_dim: ffn,
                expert_count: e,
                top_k: 2,
                vocab_size: vocab,
                tensor_ggml_type: GGML_TYPE_F16,
                token_embd_override: Some(vec![0.5_f32; h * vocab]),
                layer_router_overrides: rmap,
                ..TestQwen4Spec::default()
            },
        );
    };
    let f16_01 = base.join("qwen4_f16_01");
    let f16_23 = base.join("qwen4_f16_23");
    make_f16_fixture(&f16_01, [0, 1]);
    make_f16_fixture(&f16_23, [2, 3]);

    for (model_dir, expected) in [(&f16_01, vec![0_usize, 1]), (&f16_23, vec![2_usize, 3])] {
        let prof_p = base.join(format!("prof_{}.json", expected[0]));
        let out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            model_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            prof_p.to_str().unwrap(),
        ]))
        .unwrap();
        let doc = parse_json_doc(&out).unwrap();
        assert_eq!(
            doc.get("route_conservation_verified")
                .and_then(DocValue::as_bool),
            Some(true)
        );
        let sel_p = base.join(format!("sel_{}.json", expected[0]));
        let sel_s = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "select",
            "--profile",
            prof_p.to_str().unwrap(),
            "--constraints",
            con2.to_str().unwrap(),
            "--out",
            sel_p.to_str().unwrap(),
        ]))
        .unwrap();
        let sdoc = parse_json_doc(&sel_s).unwrap();
        let kept: Vec<usize> = sdoc
            .get("layers")
            .and_then(|l| l.get("0"))
            .and_then(|l0| l0.get("new_to_old"))
            .and_then(DocValue::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_usize().unwrap())
            .collect();
        assert_eq!(
            kept, expected,
            "F16 Qwen4 CLI profile -> select must match real forward {expected:?}"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_component_profile_routes_non_qwen4_moe_via_family_auto_adapter() {
    let base = std::env::temp_dir().join(format!("tv_comp_adapt_moe_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    let split_path = base.join("split.json");
    fs::create_dir_all(&base).unwrap();
    fs::write(
        &split_path,
        r#"{"data_domain":"calibration","domains":["code","math"],"samples":[{"domain":"code","tokens":[1,2,3]}]}"#,
    )
    .unwrap();

    // (a) Incomplete Mixtral fails TV-19 preflight AND fails tv component profile (even with --synthetic-demo)!
    let inc_mixtral = base.join("mixtral_incomplete");
    fs::create_dir_all(&inc_mixtral).unwrap();
    fs::write(
        inc_mixtral.join("config.json"),
        r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":8,"num_experts_per_tok":2}"#,
    )
    .unwrap();
    write_minimal_hf_tokenizer(&inc_mixtral, 16);
    write_safetensors_file(
        &inc_mixtral.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", &[16, 32], vec![0.0; 16 * 32]),
            ("model.norm.weight", &[32], vec![1.0; 32]),
            (
                "model.layers.0.block_sparse_moe.gate.weight",
                &[8, 32],
                vec![0.0; 8 * 32],
            ),
        ],
    );
    let adapt_inc = auto_adapt_model_path(&inc_mixtral).unwrap();
    assert!(
        !adapt_inc.preflight_ok,
        "incomplete Mixtral must fail TV-19 preflight"
    );
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            inc_mixtral.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            base.join("inc.json").to_str().unwrap(),
        ]))
        .is_err()
    );
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            inc_mixtral.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            base.join("inc_demo.json").to_str().unwrap(),
            "--synthetic-demo",
        ]))
        .is_err()
    );

    // (b) TV-20: ALL FIVE complete non-Qwen4 SafeTensors MoE families (including Qwen3-MoE with
    //     both positive & negated router gate weights) pass `auto_adapt_model_path` (`preflight_ok == true`)
    //     and explicitly fail closed with CoreError::Unsupported for observed profiling (NEVER emitting
    //     hash-scored `"observed"` routing or fake latency=10)!
    for (label, family, negate) in [
        ("qwen3_pos", "qwen3_moe", false),
        ("qwen3_neg", "qwen3_moe", true),
        ("deepseek_v3", "deepseek_v3", false),
        ("mixtral", "mixtral", false),
        ("inkling2", "inkling2", false),
        ("nemotron_h", "nemotron_h", false),
    ] {
        let dir = base.join(label);
        build_complete_st_moe_fixture(&dir, family, negate);
        let adapt = auto_adapt_model_path(&dir).unwrap();
        assert!(
            adapt.preflight_ok,
            "complete {label} fixture must pass TV-19 preflight: missing={:?}",
            adapt.missing_tensors
        );
        let err = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            base.join(format!("{label}.json")).to_str().unwrap(),
        ]))
        .unwrap_err();
        assert!(
            matches!(err, CoreError::Unsupported(_)),
            "{label} without real stateful router hook must fail closed with CoreError::Unsupported, got {err:?}"
        );
    }

    // (c) Explicit --synthetic-demo emits synthetic_demo / synthetic_unverified / latency_ms: null,
    //     AND `tv component select` STRICTLY REJECTS any synthetic_demo profile!
    let qwen3_dir = base.join("qwen3_pos");
    let synth_prof = base.join("qwen3_synth.json");
    let synth_out = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "profile",
        "--input",
        qwen3_dir.to_str().unwrap(),
        "--split",
        split_path.to_str().unwrap(),
        "--out",
        synth_prof.to_str().unwrap(),
        "--synthetic-demo",
    ]))
    .unwrap();
    let sdoc = parse_json_doc(&synth_out).unwrap();
    assert_eq!(
        sdoc.get("provenance").and_then(DocValue::as_str),
        Some("synthetic_demo")
    );
    assert_eq!(
        sdoc.get("status").and_then(DocValue::as_str),
        Some("synthetic_unverified")
    );
    assert_eq!(
        sdoc.get("production_eligible").and_then(DocValue::as_bool),
        Some(false)
    );
    assert!(matches!(sdoc.get("latency_ms"), Some(DocValue::Null)));
    assert!(!synth_out.contains("\"status\":\"observed\""));

    let con = base.join("con.json");
    fs::write(
        &con,
        r#"{"target_experts":4,"k":2,"protected":[],"seed":1}"#,
    )
    .unwrap();
    let sel_err = execute_tv_cli(&sv(&[
        "tv",
        "component",
        "select",
        "--profile",
        synth_prof.to_str().unwrap(),
        "--constraints",
        con.to_str().unwrap(),
        "--out",
        base.join("reject_sel.json").to_str().unwrap(),
    ]))
    .unwrap_err();
    assert!(
        matches!(sel_err, CoreError::ArtifactVerify(_)),
        "select MUST reject synthetic_demo profile, got {sel_err:?}"
    );

    // (d) Config-only (MetadataOnly) directory MUST still fail closed!
    let meta_dir = base.join("mixtral_meta_only");
    fs::create_dir_all(&meta_dir).unwrap();
    fs::write(
        meta_dir.join("config.json"),
        r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_local_experts":8,"num_experts_per_tok":2}"#,
    )
    .unwrap();
    assert!(
        execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            meta_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            base.join("fail.json").to_str().unwrap(),
        ]))
        .is_err()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_compose_apply_and_undo_restores_exact_semantic_digest() {
    let base = std::env::temp_dir().join(format!("tv_apply_undo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // Test BOTH default budget 65,536 AND non-default observer budget 32,768 (TV-14)!
    for (tag, budget) in [
        ("default_65536", 65_536_usize),
        ("nondefault_32768", 32_768_usize),
    ] {
        let edits_path = base.join(format!("edits_{tag}.json"));
        fs::write(
            &edits_path,
            format!(
                r#"{{"operation_id":"op-{tag}","ops":[{{"kind":"attach_observer","id":"obs_{tag}","site":"epilogue.post_mix_norm","max_single_bytes":{budget}}}]}}"#
            ),
        )
        .unwrap();
        let edited_dir = base.join(format!("edited_{tag}"));
        let apply_out = execute_tv_cli(&sv(&[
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
        let apply_doc = parse_json_doc(&apply_out).unwrap();
        let before = apply_doc
            .get("parent_digest")
            .and_then(DocValue::as_str)
            .unwrap();
        let after = apply_doc
            .get("new_digest")
            .and_then(DocValue::as_str)
            .unwrap();
        assert_ne!(before, after);

        let restored_dir = base.join(format!("restored_{tag}"));
        let undo_out = execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "undo",
            "--input",
            edited_dir.to_str().unwrap(),
            "--inverse",
            edited_dir.join("inverse.json").to_str().unwrap(),
            "--out",
            restored_dir.to_str().unwrap(),
        ]))
        .unwrap();
        let undo_doc = parse_json_doc(&undo_out).unwrap();
        assert_eq!(
            undo_doc.get("restored_digest").and_then(DocValue::as_str),
            Some(before),
            "undo with observer budget {budget} must restore exact pre-edit digest"
        );
        assert_eq!(
            undo_doc
                .get("digest_parity_exact")
                .and_then(DocValue::as_bool),
            Some(true)
        );
    }

    // TV-14 negative test: replacing edited_graph.json with `{}` MUST fail `tv compose undo` cleanly!
    let corrupt_dir = base.join("edited_nondefault_32768");
    fs::write(corrupt_dir.join("edited_graph.json"), "{}").unwrap();
    let corrupt_out = base.join("restored_should_fail");
    let err = execute_tv_cli(&sv(&[
        "tv",
        "compose",
        "undo",
        "--input",
        corrupt_dir.to_str().unwrap(),
        "--inverse",
        corrupt_dir.join("inverse.json").to_str().unwrap(),
        "--out",
        corrupt_out.to_str().unwrap(),
    ]));
    assert!(
        err.is_err(),
        "empty {{}} edited_graph.json MUST fail tv compose undo!"
    );
    assert!(
        !corrupt_out.exists(),
        "failed undo MUST NOT write restored output directory"
    );

    let _ = fs::remove_dir_all(&base);
}

#[path = "component_audit_tests.rs"]
mod audit_tests;
