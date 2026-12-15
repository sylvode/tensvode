//! Unit & regression tests for `tv compose` CLI including `TV-04` multi-token stateful compare,
//! final_hidden-only comparison, Q-negated KV divergence, and routing-only divergence localization.

use super::*;
use crate::component_cli::{TestQwen4Spec, build_test_qwen4_gguf, build_test_qwen4_gguf_custom};

fn sv(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn reject_incomplete_or_nonfinite_pairs() {
    let a = Some([1.0_f32].as_slice());
    assert_eq!(checked_diff(a, a).unwrap(), 0.0);
    assert!(checked_diff(None, None).is_err());
    assert!(checked_diff(a, None).is_err());
    assert!(checked_diff(Some(&[]), Some(&[])).is_err());
    assert!(checked_diff(a, Some(&[1.0, 2.0])).is_err());
    assert!(checked_diff(a, Some(&[f32::NAN])).is_err());
    assert!(checked_diff(a, Some(&[f32::INFINITY])).is_err());
}

#[test]
fn reject_unknown_or_mistyped_fields() {
    for raw in [
        r#"{}"#,
        r#"{"model":"tier0","edit":[]}"#,
        r#"{"model":"tier0","need_logits":0}"#,
        r#"{"model":"tier0","observers":[{"site":"bad","max_bytes":-1}]}"#,
    ] {
        assert!(validate_manifest_fields(&parse_json_doc(raw).unwrap()).is_err());
    }
}

#[test]
fn t_a1_08_pos() {
    let base = std::env::temp_dir().join(format!("tv_a1_08_pos_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let ref_dir = base.join("ref_gguf");
    let cand_same_dir = base.join("cand_same");
    let cand_pert_dir = base.join("cand_pert");
    let _ = build_test_qwen4_gguf(&ref_dir, 2, 32, 16, 4, 2, 16, 0.0);
    let _ = build_test_qwen4_gguf(&cand_same_dir, 2, 32, 16, 4, 2, 16, 0.0);
    let _ = build_test_qwen4_gguf(&cand_pert_dir, 2, 32, 16, 4, 2, 16, 0.02);

    let proto_path = base.join("protocol.json");
    fs::write(
        &proto_path,
        r#"{"require_logits":true,"require_final_hidden":true,"max_abs_tol":1e-5,"cases":[{"tokens":[1,2,3]}]}"#,
    )
    .unwrap();

    // 1. Identity independent real GGUF comparison passes with zero diff and fixture_only=false.
    let out_id = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "compare",
        "--reference",
        ref_dir.to_str().unwrap(),
        "--candidate",
        cand_same_dir.to_str().unwrap(),
        "--protocol",
        proto_path.to_str().unwrap(),
    ]))
    .unwrap();
    let d_id = parse_json_doc(&out_id).unwrap();
    assert_eq!(
        d_id.get("status").and_then(DocValue::as_str),
        Some("reference_match")
    );
    assert_eq!(
        d_id.get("fixture_only").and_then(DocValue::as_bool),
        Some(false)
    );
    assert_eq!(
        d_id.get("independent_instances")
            .and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        d_id.get("max_logit_abs_diff").and_then(DocValue::as_f64),
        Some(0.0)
    );
    assert_eq!(
        d_id.get("max_hidden_abs_diff").and_then(DocValue::as_f64),
        Some(0.0)
    );
    assert!(matches!(d_id.get("first_divergence"), Some(DocValue::Null)));

    // 2. Non-zero weight perturbation is detected cleanly with non-zero diff & first_divergence.
    let out_pert = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "compare",
        "--reference",
        ref_dir.to_str().unwrap(),
        "--candidate",
        cand_pert_dir.to_str().unwrap(),
        "--protocol",
        proto_path.to_str().unwrap(),
    ]))
    .unwrap();
    let d_pert = parse_json_doc(&out_pert).unwrap();
    assert_eq!(
        d_pert.get("status").and_then(DocValue::as_str),
        Some("diverged")
    );
    assert!(
        d_pert
            .get("max_logit_abs_diff")
            .and_then(DocValue::as_f64)
            .unwrap()
            > 1e-4
    );
    assert!(
        d_pert
            .get("first_diverged_key")
            .and_then(DocValue::as_str)
            .is_some()
    );
    assert!(
        d_pert
            .get("first_divergence")
            .and_then(DocValue::as_table)
            .is_some()
    );

    // 3. Fixture mode explicitly tags `fixture_only` & `tier0_self_check_only` and detects perturbation.
    let spec_a = base.join("tier0_a.json");
    fs::write(&spec_a, r#"{"schema":"tv-compose/v1","model":"tier0"}"#).unwrap();
    let proto_pert = base.join("proto_pert.json");
    fs::write(
        &proto_pert,
        r#"{"require_logits":true,"require_final_hidden":true,"max_abs_tol":1e-5,"candidate_perturbation_gate":1.0}"#,
    )
    .unwrap();
    let out_fix = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "compare",
        "--reference",
        spec_a.to_str().unwrap(),
        "--candidate",
        spec_a.to_str().unwrap(),
        "--protocol",
        proto_pert.to_str().unwrap(),
        "--fixture-mode",
    ]))
    .unwrap();
    let d_fix = parse_json_doc(&out_fix).unwrap();
    assert_eq!(
        d_fix.get("fixture_only").and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        d_fix.get("scope").and_then(DocValue::as_str),
        Some("tier0_self_check_only")
    );
    assert_eq!(
        d_fix.get("status").and_then(DocValue::as_str),
        Some("diverged")
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_a1_08_neg() {
    let base = std::env::temp_dir().join(format!("tv_a1_08_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let real_dir = base.join("real_gguf");
    let _ = build_test_qwen4_gguf(&real_dir, 1, 32, 16, 4, 2, 16, 0.0);

    let spec_tier0 = base.join("tier0.json");
    fs::write(&spec_tier0, r#"{"schema":"tv-compose/v1","model":"tier0"}"#).unwrap();
    let spec_no_logits = base.join("tier0_nologits.json");
    fs::write(
        &spec_no_logits,
        r#"{"schema":"tv-compose/v1","model":"tier0","need_logits":false}"#,
    )
    .unwrap();
    let empty_cases = base.join("empty.jsonl");
    fs::write(&empty_cases, "\n   \n").unwrap();

    // 1. Cross-model fixture vs real artifact rejected.
    assert!(
        execute_tv_compose(&sv(&[
            "tv",
            "compose",
            "compare",
            "--reference",
            real_dir.to_str().unwrap(),
            "--candidate",
            spec_tier0.to_str().unwrap(),
        ]))
        .is_err()
    );

    // 2. Empty cases file rejected.
    assert!(
        execute_tv_compose(&sv(&[
            "tv",
            "compose",
            "compare",
            "--reference",
            spec_tier0.to_str().unwrap(),
            "--candidate",
            spec_tier0.to_str().unwrap(),
            "--cases",
            empty_cases.to_str().unwrap(),
            "--fixture-mode",
        ]))
        .is_err()
    );

    // 3. Missing logits when logits equivalence is requested MUST be rejected.
    assert!(
        execute_tv_compose(&sv(&[
            "tv",
            "compose",
            "compare",
            "--reference",
            spec_tier0.to_str().unwrap(),
            "--candidate",
            spec_no_logits.to_str().unwrap(),
            "--fixture-mode",
        ]))
        .is_err()
    );

    // 4. --fixture-mode on real GGUF rejected.
    assert!(
        execute_tv_compose(&sv(&[
            "tv",
            "compose",
            "compare",
            "--reference",
            real_dir.to_str().unwrap(),
            "--candidate",
            real_dir.to_str().unwrap(),
            "--fixture-mode",
        ]))
        .is_err()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_04_q_negated_multi_token_detects_divergence_at_pos_1() {
    let base = std::env::temp_dir().join(format!("tv_04_q_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let ref_dir = base.join("ref_q_pos");
    let cand_dir = base.join("cand_q_neg");

    // Distinct embeddings for tokens 1, 2, 3 so causal attention at pos=1 attends differently under Q -> -Q.
    let h = 32_usize;
    let vocab = 16_usize;
    let mut emb = vec![0.0_f32; h * vocab];
    for t in 0..vocab {
        for d in 0..h {
            emb[t * h + d] = if (t + d) % 3 == 0 {
                0.8
            } else if (t * 2 + d) % 5 == 0 {
                -0.6
            } else {
                0.15 * ((t as f32) - 4.0)
            };
        }
    }

    let ref_spec = TestQwen4Spec {
        main_layers: 2,
        hidden_dim: h,
        ffn_dim: 16,
        expert_count: 4,
        top_k: 2,
        vocab_size: vocab,
        q_proj_scale: 1.0,
        token_embd_override: Some(emb.clone()),
        ..TestQwen4Spec::default()
    };
    let cand_spec = TestQwen4Spec {
        q_proj_scale: -1.0, // Negated Q projection: I -> -I!
        token_embd_override: Some(emb),
        ..ref_spec.clone_for_test()
    };
    let _ = build_test_qwen4_gguf_custom(&ref_dir, &ref_spec);
    let _ = build_test_qwen4_gguf_custom(&cand_dir, &cand_spec);

    for (label, cases_json) in [
        (
            "seq2",
            r#"{"require_logits":true,"require_final_hidden":true,"require_routing":true,"max_abs_tol":1e-5,"cases":[{"tokens":[1,2]}]}"#,
        ),
        (
            "seq3",
            r#"{"require_logits":true,"require_final_hidden":true,"require_routing":true,"max_abs_tol":1e-5,"cases":[{"tokens":[1,2,3]}]}"#,
        ),
    ] {
        let proto_path = base.join(format!("proto_{label}.json"));
        fs::write(&proto_path, cases_json).unwrap();
        let out = execute_tv_compose(&sv(&[
            "tv",
            "compose",
            "compare",
            "--reference",
            ref_dir.to_str().unwrap(),
            "--candidate",
            cand_dir.to_str().unwrap(),
            "--protocol",
            proto_path.to_str().unwrap(),
        ]))
        .unwrap();
        let doc = parse_json_doc(&out).unwrap();
        assert_eq!(
            doc.get("status").and_then(DocValue::as_str),
            Some("diverged"),
            "Q-negated {label} must diverge"
        );
        let fd = doc
            .get("first_divergence")
            .and_then(DocValue::as_table)
            .unwrap();
        assert_eq!(
            fd.get("token_pos").and_then(DocValue::as_usize),
            Some(1),
            "Q-negated divergence must occur at token pos 1 (first multi-token KV step)"
        );
        assert!(
            doc.get("max_hidden_abs_diff")
                .and_then(DocValue::as_f64)
                .unwrap()
                > 1e-4
        );
        assert!(
            doc.get("max_logit_abs_diff")
                .and_then(DocValue::as_f64)
                .unwrap()
                > 1e-4
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_04_final_norm_perturbed_final_hidden_only_excludes_lm_logits() {
    let base = std::env::temp_dir().join(format!("tv_04_norm_hidden_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let ref_dir = base.join("ref_norm1");
    let cand_dir = base.join("cand_norm2");

    let ref_spec = TestQwen4Spec {
        main_layers: 2,
        hidden_dim: 32,
        ffn_dim: 16,
        expert_count: 4,
        top_k: 2,
        vocab_size: 16,
        output_norm_scale: 1.0,
        ..TestQwen4Spec::default()
    };
    let cand_spec = TestQwen4Spec {
        output_norm_scale: 2.0,
        ..ref_spec.clone_for_test()
    };
    let _ = build_test_qwen4_gguf_custom(&ref_dir, &ref_spec);
    let _ = build_test_qwen4_gguf_custom(&cand_dir, &cand_spec);

    // Request ONLY final_hidden (lm_logits OFF, routing OFF).
    let proto_path = base.join("proto_hidden_only.json");
    fs::write(
        &proto_path,
        r#"{"require_logits":false,"require_final_hidden":true,"require_routing":false,"max_abs_tol":1e-5,"cases":[{"tokens":[1,2]}]}"#,
    )
    .unwrap();

    let out = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "compare",
        "--reference",
        ref_dir.to_str().unwrap(),
        "--candidate",
        cand_dir.to_str().unwrap(),
        "--protocol",
        proto_path.to_str().unwrap(),
    ]))
    .unwrap();
    let doc = parse_json_doc(&out).unwrap();
    assert_eq!(
        doc.get("status").and_then(DocValue::as_str),
        Some("diverged")
    );
    assert!(
        doc.get("max_hidden_abs_diff")
            .and_then(DocValue::as_f64)
            .unwrap()
            > 0.1
    );
    assert!(matches!(
        doc.get("max_logit_abs_diff"),
        Some(DocValue::Null)
    ));

    for key_field in ["compared_keys", "compared_output_keys"] {
        let keys: Vec<&str> = doc
            .get(key_field)
            .and_then(DocValue::as_array)
            .unwrap()
            .iter()
            .filter_map(DocValue::as_str)
            .collect();
        assert!(
            keys.contains(&"final_hidden"),
            "{key_field} must contain final_hidden: {keys:?}"
        );
        assert!(
            !keys.contains(&"lm_logits"),
            "{key_field} must NOT contain disabled lm_logits: {keys:?}"
        );
    }

    let fd = doc
        .get("first_divergence")
        .and_then(DocValue::as_table)
        .unwrap();
    assert_eq!(
        fd.get("site").and_then(DocValue::as_str),
        Some("final_hidden")
    );
    assert_eq!(fd.get("token_pos").and_then(DocValue::as_usize), Some(0));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_04_routing_only_perturbation_reports_exact_pos_and_layer() {
    let base = std::env::temp_dir().join(format!("tv_04_route_only_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let ref_dir = base.join("ref_route");
    let cand_dir = base.join("cand_route");

    let h = 32_usize;
    let e = 8_usize;
    let mut layer1_ref = vec![0.0_f32; h * e];
    let mut layer1_cand = vec![0.0_f32; h * e];
    for exp in 0..e {
        for d in 0..h {
            // Ref strongly prefers experts 6 & 7 on layer 1; cand strongly prefers experts 0 & 1!
            layer1_ref[exp * h + d] = if exp >= 6 { 1.0 } else { -1.0 };
            layer1_cand[exp * h + d] = if exp <= 1 { 1.0 } else { -1.0 };
        }
    }
    // Positive token embeddings so dot(h, +1) > 0 and dot(h, -1) < 0 at layer 1.
    let emb = vec![0.5_f32; h * 16];

    let mut r_map = BTreeMap::new();
    r_map.insert(1_usize, layer1_ref);
    let mut c_map = BTreeMap::new();
    c_map.insert(1_usize, layer1_cand);

    let ref_spec = TestQwen4Spec {
        main_layers: 2,
        hidden_dim: h,
        ffn_dim: 16,
        expert_count: e,
        top_k: 2,
        vocab_size: 16,
        token_embd_override: Some(emb.clone()),
        layer_router_overrides: r_map,
        ..TestQwen4Spec::default()
    };
    let cand_spec = TestQwen4Spec {
        token_embd_override: Some(emb),
        layer_router_overrides: c_map,
        ..ref_spec.clone_for_test()
    };
    let _ = build_test_qwen4_gguf_custom(&ref_dir, &ref_spec);
    let _ = build_test_qwen4_gguf_custom(&cand_dir, &cand_spec);

    let proto_path = base.join("proto_route.json");
    fs::write(
        &proto_path,
        r#"{"require_logits":false,"require_final_hidden":false,"require_routing":true,"max_abs_tol":1e-5,"cases":[{"tokens":[1,2]}]}"#,
    )
    .unwrap();

    let out = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "compare",
        "--reference",
        ref_dir.to_str().unwrap(),
        "--candidate",
        cand_dir.to_str().unwrap(),
        "--protocol",
        proto_path.to_str().unwrap(),
    ]))
    .unwrap();
    let doc = parse_json_doc(&out).unwrap();
    assert_eq!(
        doc.get("status").and_then(DocValue::as_str),
        Some("diverged")
    );
    assert!(
        doc.get("routing_id_mismatches")
            .and_then(DocValue::as_usize)
            .unwrap()
            >= 1
    );
    let fd = doc
        .get("first_divergence")
        .and_then(DocValue::as_table)
        .unwrap();
    assert_eq!(fd.get("token_pos").and_then(DocValue::as_usize), Some(0));
    assert_eq!(fd.get("layer_idx").and_then(DocValue::as_usize), Some(1));
    assert_eq!(
        fd.get("site").and_then(DocValue::as_str),
        Some("blk.1.selected_expert_ids")
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tv_compose_families_and_adapt_cli_subcommands() {
    let fam_out = execute_tv_compose(&sv(&["tv", "compose", "families"])).unwrap();
    let fam_doc = parse_json_doc(&fam_out).unwrap();
    assert_eq!(
        fam_doc.get("family_count").and_then(DocValue::as_usize),
        Some(10)
    );
    assert_eq!(
        fam_doc
            .get("baseline_context_tokens")
            .and_then(DocValue::as_usize),
        Some(1_048_576)
    );

    let base = std::env::temp_dir().join(format!("tv_compose_adapt_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let model_dir = base.join("qwen4_model");
    let _ = build_test_qwen4_gguf(&model_dir, 2, 32, 16, 8, 2, 16, 0.0);
    let out_json = base.join("adapt_report.json");
    let adapt_out = execute_tv_compose(&sv(&[
        "tv",
        "compose",
        "adapt",
        "--input",
        model_dir.to_str().unwrap(),
        "--out",
        out_json.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(out_json.is_file());
    let doc = parse_json_doc(&adapt_out).unwrap();
    assert_eq!(
        doc.get("family").and_then(DocValue::as_str),
        Some("qwen4exp")
    );
    assert_eq!(
        doc.get("preflight_ok").and_then(DocValue::as_bool),
        Some(true)
    );
    assert_eq!(
        doc.get("baseline_context_tokens")
            .and_then(DocValue::as_usize),
        Some(1_048_576)
    );
    let _ = fs::remove_dir_all(&base);
}

trait CloneTestSpec {
    fn clone_for_test(&self) -> TestQwen4Spec;
}

impl CloneTestSpec for TestQwen4Spec {
    fn clone_for_test(&self) -> TestQwen4Spec {
        TestQwen4Spec {
            main_layers: self.main_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            expert_count: self.expert_count,
            top_k: self.top_k,
            vocab_size: self.vocab_size,
            weight_salt: self.weight_salt,
            tensor_ggml_type: self.tensor_ggml_type,
            q_proj_scale: self.q_proj_scale,
            output_norm_scale: self.output_norm_scale,
            license: self.license.clone(),
            token_embd_override: self.token_embd_override.clone(),
            layer_router_overrides: self.layer_router_overrides.clone(),
            layer_expert_gate_overrides: self.layer_expert_gate_overrides.clone(),
            layer_expert_up_overrides: self.layer_expert_up_overrides.clone(),
            layer_expert_down_overrides: self.layer_expert_down_overrides.clone(),
        }
    }
}
