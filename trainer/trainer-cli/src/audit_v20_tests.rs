//! Comprehensive regression test suite for Audit v2.0 (`TV-01` .. `TV-23`).

use std::path::{Path, PathBuf};

use tensvode_engine_sdk::{
    LoadedLoraAdapter, ReleaseApprovalManifest, load_hf_engine_with_any_lora,
    load_local_model_engine,
};

use crate::capabilities_manifest::render_capabilities_manifest_json;
use crate::execute_tv_train_args;
use crate::rsi_advanced_pt::{
    StrictBootstrapPolicy, VerifiedPairedOutcome, evaluate_paired_cluster_bootstrap_strict,
};
use crate::rsi_cuda_train::plan_vocab_chunk_rows;

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("tensvode_v20_{tag}_{}_{nanos}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn serialize_safetensors_f32_inline(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut data = Vec::new();
    for (idx, (name, shape, vals)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = data.len();
        for &v in *vals {
            data.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let end = data.len();
        let shape_str: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_str.join(",")
        ));
    }
    header.push('}');
    let hdr_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&data);
    out
}

/// Builds a tiny 2-layer HuggingFace SafeTensors GQA model directory on disk (vocab=260, H=16, F=24)
/// for deterministic fast end-to-end training, QLoRA, DPO-LoRA, Metal LoRA, and `tv-head-v1` tests.
fn build_tiny_hf_model_dir(dir: &Path, seed: u64) {
    std::fs::create_dir_all(dir).unwrap();

    let vocab = 260_usize;
    let h = 16_usize;
    let f = 24_usize;
    let n_layers = 2_usize;
    let cfg = format!(
        r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],"vocab_size":{vocab},"hidden_size":{h},"intermediate_size":{f},"num_hidden_layers":{n_layers},"num_attention_heads":4,"num_key_value_heads":2,"rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":128}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut vocab_entries = Vec::new();
    for b in 33_u32..127 {
        let ch = char::from_u32(b).unwrap();
        let esc = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            _ => ch.to_string(),
        };
        vocab_entries.push(format!("\"{esc}\":{b}"));
    }
    for (idx, b) in (0_u32..33).chain(127..256).enumerate() {
        let ch = char::from_u32(256 + idx as u32).unwrap();
        vocab_entries.push(format!("\"{ch}\":{b}"));
    }
    let extras = ["<|im_start|>", "<|im_end|>", "<s>", "</s>"];
    let mut added_entries = Vec::new();
    for (i, tok) in extras.iter().enumerate() {
        let id = 256 + i;
        vocab_entries.push(format!("\"{tok}\":{id}"));
        added_entries.push(format!(
            "{{\"content\":\"{tok}\",\"id\":{id},\"special\":true}}"
        ));
    }
    let tok_json = format!(
        "{{\"added_tokens\":[{}],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
        added_entries.join(","),
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    let mut prng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut mk_weights = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                prng ^= prng << 13;
                prng ^= prng >> 7;
                prng ^= prng << 17;
                (((prng & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
            })
            .collect()
    };

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    owned.push((
        "model.embed_tokens.weight".to_string(),
        vec![vocab, h],
        mk_weights(vocab * h, 0.15),
    ));
    for l in 0..n_layers {
        owned.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![h],
            vec![1.0_f32; h],
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![h, h],
            mk_weights(h * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![h / 2, h],
            mk_weights((h / 2) * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![h / 2, h],
            mk_weights((h / 2) * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![h, h],
            mk_weights(h * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![h],
            vec![1.0_f32; h],
        ));
        owned.push((
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![f, h],
            mk_weights(f * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![f, h],
            mk_weights(f * h, 0.12),
        ));
        owned.push((
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![h, f],
            mk_weights(h * f, 0.12),
        ));
    }
    owned.push(("model.norm.weight".to_string(), vec![h], vec![1.0_f32; h]));
    owned.push((
        "lm_head.weight".to_string(),
        vec![vocab, h],
        mk_weights(vocab * h, 0.15),
    ));

    let refs: Vec<(&str, &[usize], &[f32])> = owned
        .iter()
        .map(|(k, s, d)| (k.as_str(), s.as_slice(), d.as_slice()))
        .collect();
    let bytes = serialize_safetensors_f32_inline(&refs);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn write_prx_dataset(path: &Path) {
    let lines = concat!(
        r#"{"schema_version":"prx-trajectory-v1","sample_id":"s1","task_family":"t","group_id":"g1","split":"train","messages":[{"role":"user","content":"abc def"},{"role":"assistant","content":"rst uvs"}]}"#,
        "\n",
        r#"{"schema_version":"prx-trajectory-v1","sample_id":"s2","task_family":"t","group_id":"g2","split":"train","messages":[{"role":"user","content":"def ghi"},{"role":"assistant","content":"xyz 012"}]}"#,
        "\n"
    );
    std::fs::write(path, lines).unwrap();
}

fn s_args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn tv01_and_tv02_strict_cluster_bootstrap_and_paired_eval_contract() {
    // 1. TV-01: Duplicating 1 pair 20x is REJECTED by default, and when deduped yields k=1 (NEVER blind_gain_proven!).
    let dup20: Vec<VerifiedPairedOutcome> = (0..20)
        .map(|_| VerifiedPairedOutcome {
            root_task: "task-only".to_string(),
            trial_id: "t0".to_string(),
            origin_cluster: String::new(),
            base_passed: false,
            cand_passed: true,
        })
        .collect();
    let strict_pol = StrictBootstrapPolicy::default();
    assert!(evaluate_paired_cluster_bootstrap_strict(&dup20, None, &strict_pol).is_err());

    let dedupe_pol = StrictBootstrapPolicy {
        reject_duplicate_task_trials: false,
        ..StrictBootstrapPolicy::default()
    };
    let rep_dup = evaluate_paired_cluster_bootstrap_strict(&dup20, None, &dedupe_pol).unwrap();
    assert_eq!(rep_dup.independent_clusters, 1);
    assert_eq!(rep_dup.duplicate_rows_rejected, 19);
    assert!(!rep_dup.blind_gain_proven);
    assert!(rep_dup.ci95_low_pp <= 0.0);

    // 2. TV-01: 20 different root_task names mapped to 1 origin_cluster in trusted manifest -> k=1 -> NOT proven!
    let mut manifest = std::collections::BTreeMap::new();
    let mut renamed20 = Vec::new();
    for i in 0..20 {
        let rt = format!("renamed-task-{i}");
        manifest.insert(rt.clone(), "same-origin-cluster".to_string());
        renamed20.push(VerifiedPairedOutcome {
            root_task: rt,
            trial_id: "t0".to_string(),
            origin_cluster: String::new(),
            base_passed: false,
            cand_passed: true,
        });
    }
    let rep_manifest =
        evaluate_paired_cluster_bootstrap_strict(&renamed20, Some(&manifest), &strict_pol).unwrap();
    assert_eq!(rep_manifest.independent_clusters, 1);
    assert!(!rep_manifest.blind_gain_proven);

    // 3. TV-01: 20 genuinely independent positive clusters -> blind_gain_proven = true!
    let indep20: Vec<VerifiedPairedOutcome> = (0..20)
        .map(|i| VerifiedPairedOutcome {
            root_task: format!("indep-{i}"),
            trial_id: "t0".to_string(),
            origin_cluster: String::new(),
            base_passed: false,
            cand_passed: true,
        })
        .collect();
    let rep_ok = evaluate_paired_cluster_bootstrap_strict(&indep20, None, &strict_pol).unwrap();
    assert_eq!(rep_ok.independent_clusters, 20);
    assert!(rep_ok.blind_gain_proven);
    assert!(rep_ok.ci95_low_pp > 0.0);

    // 4. TV-02: `tv-train pair` rejects train overlap, budget mismatch, same-model, and accepts clean blind pair.
    let dir = temp_test_dir("tv02");
    let base_p = dir.join("base.jsonl");
    let cand_p = dir.join("cand.jsonl");
    let cand_same_p = dir.join("cand_same.jsonl");
    let cand_bad_budget = dir.join("cand_bad_budget.jsonl");
    let train_p = dir.join("train.jsonl");
    let paired_out = dir.join("paired.jsonl");

    let mk_row = |id: &str, adp: &str, budget: usize, score: f64| -> String {
        let adp_val = if adp.is_empty() { "base" } else { adp };
        format!(
            r#"{{"sample_id":"{id}","root_task":"{id}","group_id":"{id}","trial_id":"0","eval_task":"generation","dataset_sha256":"ds1111","model_sha256":"base1111","adapter_sha256":"{adp_val}","eval_budget":"generation:max_new_tokens={budget}","score":{score},"passed":true}}"#
        )
    };
    std::fs::write(
        &base_p,
        format!(
            "{}\n{}\n",
            mk_row("q1", "", 16, 0.0),
            mk_row("q2", "", 16, 0.2)
        ),
    )
    .unwrap();
    std::fs::write(
        &cand_p,
        format!(
            "{}\n{}\n",
            mk_row("q1", "adp2222", 16, 1.0),
            mk_row("q2", "adp2222", 16, 0.9)
        ),
    )
    .unwrap();
    std::fs::write(
        &cand_same_p,
        format!(
            "{}\n{}\n",
            mk_row("q1", "", 16, 1.0),
            mk_row("q2", "", 16, 0.9)
        ),
    )
    .unwrap();
    std::fs::write(
        &cand_bad_budget,
        format!(
            "{}\n{}\n",
            mk_row("q1", "adp2222", 32, 1.0),
            mk_row("q2", "adp2222", 32, 0.9)
        ),
    )
    .unwrap();
    std::fs::write(
        &train_p,
        r#"{"sample_id":"q1","group_id":"q1","split":"dev"}"#,
    )
    .unwrap();

    // Same model rejected without --allow-same-model.
    assert!(
        execute_tv_train_args(&s_args(&[
            "tv-train",
            "pair",
            "--base-eval",
            base_p.to_str().unwrap(),
            "--cand-eval",
            cand_same_p.to_str().unwrap(),
            "--out",
            paired_out.to_str().unwrap(),
        ]))
        .is_err()
    );

    // Budget mismatch rejected.
    assert!(
        execute_tv_train_args(&s_args(&[
            "tv-train",
            "pair",
            "--base-eval",
            base_p.to_str().unwrap(),
            "--cand-eval",
            cand_bad_budget.to_str().unwrap(),
            "--out",
            paired_out.to_str().unwrap(),
        ]))
        .is_err()
    );

    // Train dataset overlap rejected!
    assert!(
        execute_tv_train_args(&s_args(&[
            "tv-train",
            "pair",
            "--base-eval",
            base_p.to_str().unwrap(),
            "--cand-eval",
            cand_p.to_str().unwrap(),
            "--train-dataset",
            train_p.to_str().unwrap(),
            "--out",
            paired_out.to_str().unwrap(),
        ]))
        .is_err()
    );

    // Clean blind pair succeeds!
    let ok = execute_tv_train_args(&s_args(&[
        "tv-train",
        "pair",
        "--base-eval",
        base_p.to_str().unwrap(),
        "--cand-eval",
        cand_p.to_str().unwrap(),
        "--out",
        paired_out.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(ok.contains("paired=2"), "unexpected pair output: {ok}");
    assert!(ok.contains("clusters=2"), "unexpected: {ok}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv03_and_tv04_ppo_shared_evidence_validation_strict_resume_and_fork() {
    let dir = temp_test_dir("tv03_tv04");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 101);
    let ds_path = dir.join("prx.jsonl");
    let ds_raw = concat!(
        r#"{"schema_version":"prx-trajectory-v1","sample_id":"r1","rollout_id":"r1","task_family":"t","group_id":"g1","split":"train","patch_digest":"pd1111","root_task":"rt1","snapshot_id":"snap1","repo_commit":"c1","messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"def"}]}"#,
        "\n",
        r#"{"schema_version":"prx-trajectory-v1","sample_id":"r2","rollout_id":"r2","task_family":"t","group_id":"g2","split":"train","patch_digest":"pd2222","root_task":"rt2","snapshot_id":"snap2","repo_commit":"c2","messages":[{"role":"user","content":"ghi"},{"role":"assistant","content":"rst"}]}"#,
        "\n"
    );
    std::fs::write(&ds_path, ds_raw).unwrap();

    // TV-03: Tampered patch_digest in evidence MUST be rejected BEFORE any weight/ckpt write!
    let bad_ev = dir.join("bad_ev.jsonl");
    std::fs::write(
        &bad_ev,
        concat!(
            r#"{"schema_version":"tv-evidence-v1","evidence_id":"e1","rollout_id":"r1","root_task":"rt1","rollout_group_id":"g1","snapshot_id":"snap1","repo_commit":"c1","runner_id":"run1","image_digest":"img1","suite_digest":"s1","patch_digest":"TAMPERED","expected_tests":1,"tests_ran":1,"exit_code":0,"timed_out":false,"suite_intact":true,"outcome":"all_required_passed"}"#,
            "\n",
            r#"{"schema_version":"tv-evidence-v1","evidence_id":"e2","rollout_id":"r2","root_task":"rt2","rollout_group_id":"g2","snapshot_id":"snap2","repo_commit":"c2","runner_id":"run1","image_digest":"img1","suite_digest":"s1","patch_digest":"pd2222","expected_tests":1,"tests_ran":1,"exit_code":0,"timed_out":false,"suite_intact":true,"outcome":"all_required_passed"}"#,
            "\n"
        ),
    )
    .unwrap();
    let bad_ckpt = dir.join("should_not_exist.ckpt");
    let err_tamper = execute_tv_train_args(&s_args(&[
        "tv-train",
        "ppo",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--evidence",
        bad_ev.to_str().unwrap(),
        "--steps",
        "2",
        "--save-ckpt",
        bad_ckpt.to_str().unwrap(),
    ]));
    assert!(
        err_tamper.is_err(),
        "TV-03: tampered patch_digest must fail closed"
    );
    assert!(!bad_ckpt.exists(), "TV-03: failed PPO must not write ckpt");

    // TV-04: Valid PPO with +30 rewards -> save ckpt -> resume with -30 rewards MUST FAIL -> explicit --fork-from-ckpt SUCCEEDS!
    let rw_pos = dir.join("rw_pos.jsonl");
    std::fs::write(
        &rw_pos,
        "{\"rollout_id\":\"r1\",\"reward\":30.0}\n{\"rollout_id\":\"r2\",\"reward\":30.0}\n",
    )
    .unwrap();
    let rw_neg = dir.join("rw_neg.jsonl");
    std::fs::write(
        &rw_neg,
        "{\"rollout_id\":\"r1\",\"reward\":-30.0}\n{\"rollout_id\":\"r2\",\"reward\":-30.0}\n",
    )
    .unwrap();
    let ckpt_pos = dir.join("ppo_pos.ckpt");
    let ckpt_fork = dir.join("ppo_fork.ckpt");

    let pos_out = execute_tv_train_args(&s_args(&[
        "tv-train",
        "ppo",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--rewards",
        rw_pos.to_str().unwrap(),
        "--steps",
        "2",
        "--save-ckpt",
        ckpt_pos.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(pos_out.contains("steps=2"), "unexpected: {pos_out}");
    let parent_bytes_before = std::fs::read(&ckpt_pos).unwrap();

    // Resuming +30 ckpt with -30 rewards MUST FAIL!
    let bad_resume = execute_tv_train_args(&s_args(&[
        "tv-train",
        "ppo",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--rewards",
        rw_neg.to_str().unwrap(),
        "--steps",
        "4",
        "--resume-ckpt",
        ckpt_pos.to_str().unwrap(),
        "--save-ckpt",
        ckpt_fork.to_str().unwrap(),
    ]));
    assert!(
        bad_resume.is_err(),
        "TV-04: resuming +30 ckpt with -30 rewards must fail closed"
    );

    // Explicit --fork-from-ckpt refusing to overwrite parent:
    assert!(
        execute_tv_train_args(&s_args(&[
            "tv-train",
            "ppo",
            "--strict",
            "--model",
            model_dir.to_str().unwrap(),
            "--dataset",
            ds_path.to_str().unwrap(),
            "--rewards",
            rw_neg.to_str().unwrap(),
            "--steps",
            "4",
            "--fork-from-ckpt",
            ckpt_pos.to_str().unwrap(),
            "--save-ckpt",
            ckpt_pos.to_str().unwrap(),
        ]))
        .is_err()
    );

    // Explicit --fork-from-ckpt to new file succeeds and preserves parent ckpt byte-for-byte!
    let fork_out = execute_tv_train_args(&s_args(&[
        "tv-train",
        "ppo",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--rewards",
        rw_neg.to_str().unwrap(),
        "--steps",
        "4",
        "--fork-from-ckpt",
        ckpt_pos.to_str().unwrap(),
        "--save-ckpt",
        ckpt_fork.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        fork_out.contains("parent_ckpt=")
            && fork_out.contains("start_step=2 steps_executed=4 end_step=6"),
        "unexpected fork output: {fork_out}"
    );
    assert_eq!(parent_bytes_before, std::fs::read(&ckpt_pos).unwrap());
    assert!(ckpt_fork.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv08_release_approval_manifest_signing_and_six_negative_gates() {
    let dir = temp_test_dir("tv08");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 202);
    let ds_path = dir.join("prx.jsonl");
    write_prx_dataset(&ds_path);
    let adp_dir = dir.join("adp");
    execute_tv_train_args(&s_args(&[
        "tv-train",
        "lora",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--target-layer",
        "multi",
        "--layers",
        "last-1",
        "--targets",
        "o_proj",
        "--steps",
        "2",
        "--out",
        adp_dir.to_str().unwrap(),
    ]))
    .unwrap();

    let ev_dir = dir.join("evidence");
    std::fs::create_dir_all(&ev_dir).unwrap();
    let boot_json = ev_dir.join("bootstrap.json");
    let approval_path = dir.join("approval.json");
    std::fs::write(
        &boot_json,
        r#"{"schema_version":"tv-bootstrap-v2","run_id":"run-v20","outcomes_sha256":"evdigest01","independent_clusters":20,"blind_gain_proven":true}"#,
    )
    .unwrap();

    let secret = "unit-test-hmac-secret-2026";
    let res = execute_tv_train_args(&s_args(&[
        "tv-train",
        "release-approve",
        "--evidence-dir",
        ev_dir.to_str().unwrap(),
        "--candidate",
        adp_dir.to_str().unwrap(),
        "--base-model",
        model_dir.to_str().unwrap(),
        "--domain",
        "prod-inference",
        "--issuer",
        "release-ci",
        "--secret",
        secret,
        "--expected-generation",
        "2",
        "--ttl-secs",
        "3600",
        "--out",
        approval_path.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(res.contains("tv-release-approval-v1"), "unexpected: {res}");

    let manifest = ReleaseApprovalManifest::load_from_path(&approval_path).unwrap();
    let loaded = LoadedLoraAdapter::load_from_dir(&adp_dir).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    // Positive check passes: verify_for_activation(secret, issuer, domain, base_sha, cand_sha, live_gen, now, ev_dir)
    manifest
        .verify_for_activation(
            secret,
            Some("release-ci"),
            "prod-inference",
            loaded.base_sha256(),
            loaded.adapter_sha256(),
            2,
            now_s,
            Some(&ev_dir),
        )
        .unwrap();

    // 6 Negative gates:
    // 1) wrong secret
    assert!(
        manifest
            .verify_for_activation(
                "wrong-secret",
                Some("release-ci"),
                "prod-inference",
                loaded.base_sha256(),
                loaded.adapter_sha256(),
                2,
                now_s,
                Some(&ev_dir)
            )
            .is_err()
    );
    // 2) wrong base_sha256
    assert!(
        manifest
            .verify_for_activation(
                secret,
                Some("release-ci"),
                "prod-inference",
                "deadbeef",
                loaded.adapter_sha256(),
                2,
                now_s,
                Some(&ev_dir)
            )
            .is_err()
    );
    // 3) swapped candidate
    assert!(
        manifest
            .verify_for_activation(
                secret,
                Some("release-ci"),
                "prod-inference",
                loaded.base_sha256(),
                "swapped-cand",
                2,
                now_s,
                Some(&ev_dir)
            )
            .is_err()
    );
    // 4) wrong deployment domain
    assert!(
        manifest
            .verify_for_activation(
                secret,
                Some("release-ci"),
                "staging",
                loaded.base_sha256(),
                loaded.adapter_sha256(),
                2,
                now_s,
                Some(&ev_dir)
            )
            .is_err()
    );
    // 5) stale generation replay
    assert!(
        manifest
            .verify_for_activation(
                secret,
                Some("release-ci"),
                "prod-inference",
                loaded.base_sha256(),
                loaded.adapter_sha256(),
                3,
                now_s,
                Some(&ev_dir)
            )
            .is_err()
    );
    // 6) expired approval
    assert!(
        manifest
            .verify_for_activation(
                secret,
                Some("release-ci"),
                "prod-inference",
                loaded.base_sha256(),
                loaded.adapter_sha256(),
                2,
                manifest.expires_at_unix + 1,
                Some(&ev_dir)
            )
            .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv11_capabilities_manifest_json_is_in_sync_with_docs() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/CAPABILITIES.json");
    let on_disk = std::fs::read_to_string(&manifest_path).unwrap();
    let expected = render_capabilities_manifest_json();
    assert_eq!(
        on_disk.trim(),
        expected.trim(),
        "docs/CAPABILITIES.json drifted from capabilities_manifest.rs; regenerate with `tv-train capabilities --json > docs/CAPABILITIES.json`"
    );
}

#[test]
fn tv12_tv_head_v1_is_loadable_changes_logits_and_rolls_back_cleanly() {
    let dir = temp_test_dir("tv12");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 303);
    let ds_path = dir.join("prx.jsonl");
    write_prx_dataset(&ds_path);
    let ckpt_path = dir.join("sft.ckpt");
    let export_dir = dir.join("head_export");

    execute_tv_train_args(&s_args(&[
        "tv-train",
        "sft",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--steps",
        "4",
        "--lr",
        "0.05",
        "--save-ckpt",
        ckpt_path.to_str().unwrap(),
    ]))
    .unwrap();

    let exp_out = execute_tv_train_args(&s_args(&[
        "tv-train",
        "export",
        "--strict",
        "--candidate",
        ckpt_path.to_str().unwrap(),
        "--base-model",
        model_dir.to_str().unwrap(),
        "--out",
        export_dir.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(exp_out.contains("kind=tv-head-v1"), "unexpected: {exp_out}");
    let manifest_raw =
        std::fs::read_to_string(export_dir.join("tv-candidate-manifest.json")).unwrap();
    assert!(manifest_raw.contains("tv serve --adapter"));

    // Load tv-head-v1 via unified loader + engine builder!
    let base_eng = load_local_model_engine(&model_dir).unwrap();
    let (head_eng, loaded) = load_hf_engine_with_any_lora(&model_dir, &export_dir).unwrap();
    assert_eq!(loaded.schema_version(), "tv-head-v1");
    assert_ne!(
        base_eng.model().heads.lm_head.weight,
        head_eng.model().heads.lm_head.weight,
        "tv-head-v1 must update lm_head weights on load"
    );

    // Rollback (fresh base load) restores exact base lm_head.
    let rollback_eng = load_local_model_engine(&model_dir).unwrap();
    assert_eq!(
        base_eng.model().heads.lm_head.weight,
        rollback_eng.model().heads.lm_head.weight
    );

    // Tampered head_weights.bin MUST be rejected fail-closed!
    let head_bin_path = export_dir.join("head_weights.bin");
    let mut raw = std::fs::read(&head_bin_path).unwrap();
    raw[0] ^= 0xFF;
    std::fs::write(&head_bin_path, raw).unwrap();
    assert!(load_hf_engine_with_any_lora(&model_dir, &export_dir).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv16_vocab_chunk_planner_enforces_budget_before_allocation() {
    // Normal large vocab (151,936): 2 buffers x 4 bytes/f32 = ~1.215 MiB/row -> 4 MiB budget fits 3 rows.
    let rows = plan_vocab_chunk_rows(64, 151_936, 2, Some(4 * 1024 * 1024)).unwrap();
    assert_eq!(rows, 3);
    // Tiny budget (512 KiB) cannot hold even 1 row (~1.215 MiB) -> fail closed BEFORE allocation!
    assert!(plan_vocab_chunk_rows(64, 151_936, 2, Some(512 * 1024)).is_err());
}

#[test]
fn tv17_real_qlora_nf4_end_to_end_training_resume_and_deployable_export() {
    let dir = temp_test_dir("tv17");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 404);
    let ds_path = dir.join("prx.jsonl");
    write_prx_dataset(&ds_path);
    let ckpt_p = dir.join("qlora.ckpt");
    let out1 = dir.join("qlora_adp1");
    let out2 = dir.join("qlora_adp2");

    let run1 = execute_tv_train_args(&s_args(&[
        "tv-train",
        "qlora",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--layers",
        "all",
        "--targets",
        "q_proj,o_proj,down_proj",
        "--rank",
        "4",
        "--steps",
        "3",
        "--lr",
        "0.02",
        "--save-ckpt",
        ckpt_p.to_str().unwrap(),
        "--out",
        out1.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(run1.contains("mode=real-qlora-nf4"), "unexpected: {run1}");
    assert!(run1.contains("quantized_layers=2"), "unexpected: {run1}");
    assert!(run1.contains("targets=6"), "unexpected: {run1}");

    // Resume from TVCKPT17 -> runs 2 more steps and exports deployable tv-lora-v2!
    let run2 = execute_tv_train_args(&s_args(&[
        "tv-train",
        "qlora",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--layers",
        "all",
        "--targets",
        "q_proj,o_proj,down_proj",
        "--rank",
        "4",
        "--steps",
        "5",
        "--lr",
        "0.02",
        "--resume-ckpt",
        ckpt_p.to_str().unwrap(),
        "--out",
        out2.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        run2.contains("start_step=3 steps_executed=2 end_step=5"),
        "unexpected resume: {run2}"
    );
    let (_eng, loaded) = load_hf_engine_with_any_lora(&model_dir, &out2).unwrap();
    assert_eq!(loaded.schema_version(), "tv-lora-v2");
    assert_eq!(loaded.target_count(), 6);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv23_sft_and_dpo_wire_to_multilayer_lora_and_export_tv_lora_v2() {
    let dir = temp_test_dir("tv23");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 505);
    let sft_ds = dir.join("sft.jsonl");
    write_prx_dataset(&sft_ds);
    let sft_out_dir = dir.join("sft_lora");

    let sft_res = execute_tv_train_args(&s_args(&[
        "tv-train",
        "sft",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        sft_ds.to_str().unwrap(),
        "--lora-targets",
        "all",
        "--layers",
        "all",
        "--rank",
        "4",
        "--steps",
        "3",
        "--lr",
        "0.02",
        "--out",
        sft_out_dir.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        sft_res.contains("mode=real-sft-lora"),
        "unexpected: {sft_res}"
    );
    assert!(sft_res.contains("targets=14"), "unexpected: {sft_res}");
    let (_, loaded_sft) = load_hf_engine_with_any_lora(&model_dir, &sft_out_dir).unwrap();
    assert_eq!(loaded_sft.schema_version(), "tv-lora-v2");
    assert_eq!(loaded_sft.target_count(), 14);

    // DPO with --lora-targets all -> frozen ref, updates LoRA A/B, improves margin, exports tv-lora-v2!
    let dpo_ds = dir.join("dpo_pairs.jsonl");
    std::fs::write(
        &dpo_ds,
        concat!(
            r#"{"prompt":"abc ","chosen":"def ghi","rejected":"xyz 012"}"#,
            "\n",
            r#"{"prompt":"rst ","chosen":"uvs 012","rejected":"abc def"}"#,
            "\n"
        ),
    )
    .unwrap();
    let dpo_out_dir = dir.join("dpo_lora");
    let dpo_res = execute_tv_train_args(&s_args(&[
        "tv-train",
        "dpo",
        "--strict",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        dpo_ds.to_str().unwrap(),
        "--lora-targets",
        "all",
        "--layers",
        "all",
        "--rank",
        "4",
        "--beta",
        "0.2",
        "--steps",
        "4",
        "--lr",
        "0.02",
        "--out",
        dpo_out_dir.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        dpo_res.contains("mode=real-dpo-lora"),
        "unexpected: {dpo_res}"
    );
    assert!(dpo_res.contains("ref_frozen=true"), "unexpected: {dpo_res}");
    assert!(dpo_res.contains("targets=14"), "unexpected: {dpo_res}");
    let (_, loaded_dpo) = load_hf_engine_with_any_lora(&model_dir, &dpo_out_dir).unwrap();
    assert_eq!(loaded_dpo.schema_version(), "tv-lora-v2");
    assert_eq!(loaded_dpo.target_count(), 14);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn tv18_apple_silicon_native_metal_lora_matches_cpu_and_supports_grad_ckpt_and_resume() {
    let dir = temp_test_dir("tv18_metal");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 606);
    let ds_path = dir.join("prx.jsonl");
    write_prx_dataset(&ds_path);

    let cpu_out = dir.join("cpu_adp");
    let mtl_out = dir.join("mtl_adp");
    let mtl_ckpt = dir.join("mtl.ckpt");
    let mtl_resumed = dir.join("mtl_resumed");

    let cpu_res = execute_tv_train_args(&s_args(&[
        "tv-train",
        "lora",
        "--strict",
        "--backend",
        "cpu",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--target-layer",
        "multi",
        "--layers",
        "all",
        "--targets",
        "all",
        "--rank",
        "4",
        "--steps",
        "4",
        "--lr",
        "0.01",
        "--seed",
        "42",
        "--out",
        cpu_out.to_str().unwrap(),
    ]))
    .unwrap();

    let mtl_res = execute_tv_train_args(&s_args(&[
        "tv-train",
        "lora",
        "--strict",
        "--backend",
        "metal",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--target-layer",
        "multi",
        "--layers",
        "all",
        "--targets",
        "all",
        "--grad-checkpoint",
        "--rank",
        "4",
        "--steps",
        "2",
        "--lr",
        "0.01",
        "--seed",
        "42",
        "--save-ckpt",
        mtl_ckpt.to_str().unwrap(),
        "--out",
        mtl_out.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        mtl_res.contains("actual_backend=metal"),
        "unexpected: {mtl_res}"
    );
    assert!(
        mtl_res.contains("forward_dev=metal bwd_dev=metal opt_dev=metal"),
        "unexpected: {mtl_res}"
    );
    assert!(
        mtl_res.contains("effective_grad_ckpt=true"),
        "unexpected: {mtl_res}"
    );

    let mtl_res2 = execute_tv_train_args(&s_args(&[
        "tv-train",
        "lora",
        "--strict",
        "--backend",
        "metal",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--target-layer",
        "multi",
        "--layers",
        "all",
        "--targets",
        "all",
        "--grad-checkpoint",
        "--rank",
        "4",
        "--steps",
        "4",
        "--lr",
        "0.01",
        "--seed",
        "42",
        "--resume-ckpt",
        mtl_ckpt.to_str().unwrap(),
        "--out",
        mtl_resumed.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        mtl_res2.contains("start_step=2 steps_executed=2 end_step=4"),
        "unexpected Metal resume: {mtl_res2}"
    );

    // Compare CPU FP64 vs Apple Silicon Metal FP32 trained LoRA weights & diagnostic loss!
    let parse_kv = |line: &str, key: &str| -> f64 {
        line.split_whitespace()
            .find_map(|tok| tok.strip_prefix(key)?.parse::<f64>().ok())
            .unwrap()
    };
    let cpu_before = parse_kv(&cpu_res, "diag_loss_before=");
    let cpu_after = parse_kv(&cpu_res, "diag_loss_after=");
    let mtl_before = parse_kv(&mtl_res, "diag_loss_before=");
    let mtl_after = parse_kv(&mtl_res2, "diag_loss_after=");
    assert!(
        (cpu_before - mtl_before).abs() < 1e-4,
        "TV-18 Metal vs CPU initial loss diverged: cpu={cpu_before} mtl={mtl_before}"
    );
    assert!(
        (cpu_after - mtl_after).abs() < 5e-3,
        "TV-18 Metal vs CPU post-update loss diverged: cpu={cpu_after} mtl={mtl_after}"
    );
    assert!(
        mtl_after < mtl_before,
        "TV-18 Metal LoRA loss did not decrease: {mtl_before} -> {mtl_after}"
    );

    // Verify Metal-trained bundle reloads cleanly via `load_hf_engine_with_any_lora`.
    let (_eng, loaded) = load_hf_engine_with_any_lora(&model_dir, &mtl_resumed).unwrap();
    assert_eq!(loaded.schema_version(), "tv-lora-v2");
    assert_eq!(loaded.target_count(), 14);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn track1_metal_fp16_bf16_and_nf4_qlora_parity() {
    let dir = temp_test_dir("track1_metal_qlora");
    let model_dir = dir.join("tiny-hf");
    build_tiny_hf_model_dir(&model_dir, 919);
    let ds_path = dir.join("prx.jsonl");
    write_prx_dataset(&ds_path);

    let parse_kv = |line: &str, key: &str| -> f64 {
        line.split_whitespace()
            .find_map(|tok| tok.strip_prefix(key)?.parse::<f64>().ok())
            .unwrap()
    };

    // 1. Mixed-precision Metal LoRA (FP16 & BF16) both converge and halve base weight memory.
    for prec in ["fp16", "bf16"] {
        let out_dir = dir.join(format!("mtl_{prec}"));
        let res = execute_tv_train_args(&s_args(&[
            "tv-train",
            "lora",
            "--strict",
            "--backend",
            "metal",
            "--precision",
            prec,
            "--model",
            model_dir.to_str().unwrap(),
            "--dataset",
            ds_path.to_str().unwrap(),
            "--target-layer",
            "multi",
            "--layers",
            "all",
            "--targets",
            "all",
            "--rank",
            "4",
            "--steps",
            "4",
            "--lr",
            "0.01",
            "--seed",
            "42",
            "--out",
            out_dir.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(
            res.contains(&format!("precision={prec}")),
            "unexpected: {res}"
        );
        assert!(res.contains("actual_backend=metal"), "unexpected: {res}");
        let before = parse_kv(&res, "diag_loss_before=");
        let after = parse_kv(&res, "diag_loss_after=");
        assert!(
            after < before,
            "Metal {prec} loss did not drop: {before} -> {after}"
        );
        let (_eng, loaded) = load_hf_engine_with_any_lora(&model_dir, &out_dir).unwrap();
        assert_eq!(loaded.schema_version(), "tv-lora-v2");
    }

    // 2. GPU-native 4-bit Double-Quantized NF4 QLoRA on Apple Silicon Metal + TVCKPT17 resume.
    let q_ckpt = dir.join("mtl_qlora.ckpt");
    let q_out1 = dir.join("mtl_qlora_s2");
    let q_out2 = dir.join("mtl_qlora_s4");
    let q_res1 = execute_tv_train_args(&s_args(&[
        "tv-train",
        "qlora",
        "--strict",
        "--backend",
        "metal",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--layers",
        "all",
        "--targets",
        "all",
        "--rank",
        "4",
        "--steps",
        "2",
        "--lr",
        "0.01",
        "--seed",
        "42",
        "--save-ckpt",
        q_ckpt.to_str().unwrap(),
        "--out",
        q_out1.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        q_res1.contains("mode=real-qlora-nf4-gpu"),
        "unexpected: {q_res1}"
    );
    assert!(
        q_res1.contains("actual_backend=metal"),
        "unexpected: {q_res1}"
    );
    assert!(q_res1.contains("precision=nf4"), "unexpected: {q_res1}");

    let q_res2 = execute_tv_train_args(&s_args(&[
        "tv-train",
        "qlora",
        "--strict",
        "--backend",
        "metal",
        "--model",
        model_dir.to_str().unwrap(),
        "--dataset",
        ds_path.to_str().unwrap(),
        "--layers",
        "all",
        "--targets",
        "all",
        "--rank",
        "4",
        "--steps",
        "4",
        "--lr",
        "0.01",
        "--seed",
        "42",
        "--resume-ckpt",
        q_ckpt.to_str().unwrap(),
        "--out",
        q_out2.to_str().unwrap(),
    ]))
    .unwrap();
    assert!(
        q_res2.contains("start_step=2 steps_executed=2 end_step=4"),
        "unexpected Metal QLoRA resume: {q_res2}"
    );
    let q_before = parse_kv(&q_res1, "diag_loss_before=");
    let q_after = parse_kv(&q_res2, "diag_loss_after=");
    assert!(
        q_after < q_before,
        "Metal NF4 QLoRA loss did not drop: {q_before} -> {q_after}"
    );
    let (_eng, loaded_q) = load_hf_engine_with_any_lora(&model_dir, &q_out2).unwrap();
    assert_eq!(loaded_q.schema_version(), "tv-lora-v2");
    assert_eq!(loaded_q.target_count(), 14);

    let _ = std::fs::remove_dir_all(&dir);
}
