//! Comprehensive unit and negative-path verification tests covering TV-03, TV-04, TV-05,
//! TV-06, TV-07, and TV-08 acceptance gates from `TV-RSI-Checklist-20261214.md`.
#![allow(clippy::unwrap_used)]

use std::fmt::Write as _;

use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_config::TrainerConfig;
use tensvode_trainer_loop::HybridTrainerDriver;

use crate::execute_tv_train_args;
use crate::rsi_data::{PRX_TRAJECTORY_SCHEMA_V1, TrajectoryRole, ingest_prx_trajectory_jsonl};
use crate::rsi_eval::run_real_classification_eval;
use crate::rsi_export::{export_candidate_artifact, verify_exported_candidate};
use crate::rsi_sft::{
    TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint, build_prx_assistant_sft_mask, l2_diff,
};

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("tv_rsi_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn tv03_prx_trajectory_ingest_validates_roles_tools_duplicates_leakage_and_empty_batch() {
    // 1. Valid multi-turn + tool call/result, corrupt line, duplicate ID, orphan tool result,
    //    unknown schema, disallowed split.
    let valid_line = r#"{"schema_version":"prx-trajectory-v1","sample_id":"s1","task_family":"code","group_id":"g1","split":"dev","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Read Cargo.toml"},{"role":"assistant","content":"","tool_calls":[{"id":"tc1","name":"read_file","arguments":"{\"path\":\"Cargo.toml\"}"}]},{"role":"tool","tool_call_id":"tc1","content":"[package]"},{"role":"assistant","content":"Done."}]}"#;
    let dup_line = valid_line;
    let orphan_tool = r#"{"schema_version":"prx-trajectory-v1","sample_id":"s2","task_family":"code","group_id":"g2","split":"dev","messages":[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"missing_tc","content":"oops"},{"role":"assistant","content":"ok"}]}"#;
    let unknown_schema = r#"{"schema_version":"prx-trajectory-v99","sample_id":"s3","task_family":"code","group_id":"g3","split":"dev","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}"#;
    let blind_split = r#"{"schema_version":"prx-trajectory-v1","sample_id":"s4","task_family":"code","group_id":"g4","split":"blind","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}"#;
    let mixed = format!(
        "{valid_line}\n{{CORRUPT_JSON}}\n{dup_line}\n{orphan_tool}\n{unknown_schema}\n{blind_split}\n"
    );

    let rep = ingest_prx_trajectory_jsonl(&mixed, None, true).unwrap();
    assert_eq!(rep.total_input, 6);
    assert_eq!(
        rep.accepted.len() + rep.quarantined.len() + rep.rejected.len(),
        rep.total_input,
        "J2 invariant: total == accepted + quarantined + rejected"
    );
    assert_eq!(rep.accepted.len(), 1);
    assert_eq!(rep.quarantined.len(), 3); // corrupt, dup, orphan_tool
    assert_eq!(rep.rejected.len(), 2); // unknown_schema, blind_split
    let reasons = rep.reason_counts();
    assert_eq!(reasons.get("malformed_json"), Some(&1));
    assert_eq!(reasons.get("duplicate_sample_id"), Some(&1));
    assert_eq!(reasons.get("orphan_tool_result"), Some(&1));
    assert_eq!(reasons.get("unknown_schema_version"), Some(&1));
    assert_eq!(reasons.get("disallowed_split_for_training"), Some(&1));

    // 2. Cross-split group_id leakage MUST be rejected and refuse training.
    let leak_eval = r#"{"schema_version":"prx-trajectory-v1","sample_id":"s_eval","task_family":"code","group_id":"g1","split":"eval","messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]}"#;
    let leaked = format!("{valid_line}\n{leak_eval}\n");
    let leak_rep = ingest_prx_trajectory_jsonl(&leaked, None, true).unwrap();
    assert_eq!(leak_rep.cross_split_overlap_groups, vec!["g1".to_string()]);
    assert_eq!(leak_rep.accepted.len(), 0);
    assert!(leak_rep.require_trainable().is_err());

    // 3. Manifest digest mismatch MUST fail; matching manifest MUST pass.
    let dir = tmp_dir("tv03_manifest");
    let ds_sha = hex_lower(&sha256(valid_line.as_bytes()));
    let good_manifest = dir.join("manifest_ok.json");
    let bad_manifest = dir.join("manifest_bad.json");
    std::fs::write(
        &good_manifest,
        format!(
            "{{\"schema_version\":\"{PRX_TRAJECTORY_SCHEMA_V1}\",\"split\":\"dev\",\"dataset_sha256\":\"{ds_sha}\"}}"
        ),
    )
    .unwrap();
    std::fs::write(
        &bad_manifest,
        format!(
            "{{\"schema_version\":\"{PRX_TRAJECTORY_SCHEMA_V1}\",\"split\":\"dev\",\"dataset_sha256\":\"0000\"}}"
        ),
    )
    .unwrap();
    assert!(ingest_prx_trajectory_jsonl(valid_line, Some(&good_manifest), true).is_ok());
    assert!(ingest_prx_trajectory_jsonl(valid_line, Some(&bad_manifest), true).is_err());

    // 4. All-invalid file MUST refuse to start training.
    let all_bad = "{CORRUPT_1}\n{CORRUPT_2}\n";
    let bad_rep = ingest_prx_trajectory_jsonl(all_bad, None, true).unwrap();
    assert_eq!(bad_rep.accepted.len(), 0);
    assert!(bad_rep.require_trainable().is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv04_assistant_loss_mask_strictly_excludes_system_user_tool_and_counts_truncation() {
    let line = r#"{"schema_version":"prx-trajectory-v1","sample_id":"mask1","task_family":"code","group_id":"gm1","split":"dev","messages":[{"role":"system","content":"SYS"},{"role":"user","content":"USR"},{"role":"assistant","content":"ANS1"},{"role":"tool","tool_call_id":"t1","content":"TOOL_OUT"},{"role":"assistant","content":"ANS2"}]}"#;
    // Note: tool message without preceding tool_call is invalid in J2, so include tool_call properly:
    let line_valid = r#"{"schema_version":"prx-trajectory-v1","sample_id":"mask1","task_family":"code","group_id":"gm1","split":"dev","messages":[{"role":"system","content":"SYS"},{"role":"user","content":"USR"},{"role":"assistant","content":"A1","tool_calls":[{"id":"t1","name":"ls","arguments":"{}"}]},{"role":"tool","tool_call_id":"t1","content":"TOOL_OUT"},{"role":"assistant","content":"A2"}]}"#;
    let _ = line;
    let rep = ingest_prx_trajectory_jsonl(line_valid, None, true).unwrap();
    assert_eq!(rep.accepted.len(), 1);
    assert_eq!(rep.accepted[0].messages[0].role, TrajectoryRole::System);

    // Byte-level 1-to-1 tokenizer for exact per-token verification.
    let byte_enc = |s: &str| Ok(s.as_bytes().iter().map(|&b| u32::from(b)).collect());
    let masked = build_prx_assistant_sft_mask(&rep.accepted[0], &byte_enc, 512).unwrap();
    assert!(!masked.truncated);

    // Reconstruct every supervised byte and verify NONE came from system/user/tool/headers.
    let sup_bytes: Vec<u8> = masked
        .target_ids
        .iter()
        .filter_map(|t| t.map(|id| id as u8))
        .collect();
    let sup_str = String::from_utf8(sup_bytes).unwrap();
    assert!(
        !sup_str.contains("SYS"),
        "system leaked into targets: {sup_str}"
    );
    assert!(
        !sup_str.contains("USR"),
        "user leaked into targets: {sup_str}"
    );
    assert!(
        !sup_str.contains("TOOL_OUT"),
        "tool result leaked into targets: {sup_str}"
    );
    assert!(
        sup_str.contains("A1"),
        "assistant turn 1 missing: {sup_str}"
    );
    assert!(
        sup_str.contains("A2"),
        "assistant turn 2 missing: {sup_str}"
    );
    assert_eq!(masked.supervised_tokens, sup_str.len());

    // Aggressive truncation drops assistant tokens -> zero supervised tokens cleanly detected!
    let trunc = build_prx_assistant_sft_mask(&rep.accepted[0], &byte_enc, 12).unwrap();
    assert!(trunc.truncated);
    assert!(trunc.truncated_tokens > 0);
    assert_eq!(trunc.supervised_tokens, 0);
}

#[test]
fn tv05_deterministic_checkpoint_resume_matches_continuous_and_rejects_corrupt_or_mismatch() {
    let dir = tmp_dir("tv05_ckpt");
    let ds = dir.join("sec.jsonl");
    let content = concat!(
        "{\"sample_id\":1,\"event_group_id\":\"ssh-1\",\"timestamp\":1710000001,\"label\":1,\"payload\":\"ALERT sshd failed root login\"}\n",
        "{\"sample_id\":2,\"event_group_id\":\"waf-1\",\"timestamp\":1710000002,\"label\":2,\"payload\":\"ALERT waf sqli union select\"}\n",
        "{\"sample_id\":3,\"event_group_id\":\"sys-1\",\"timestamp\":1710000003,\"label\":0,\"payload\":\"INFO systemd ok\"}\n"
    );
    std::fs::write(&ds, content).unwrap();
    let ds_str = ds.to_string_lossy().to_string();

    // Run A: continuous 9 steps
    let ckpt_cont = dir.join("cont_9.ckpt");
    let out_cont = execute_tv_train_args(&[
        "tv-train".into(),
        "train".into(),
        "--dataset".into(),
        ds_str.clone(),
        "--steps".into(),
        "9".into(),
        "--seed".into(),
        "77".into(),
        "--save-ckpt".into(),
        ckpt_cont.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(out_cont.contains("mode=micro-regression"));
    assert!(out_cont.contains("global_step=9"));
    assert!(out_cont.contains("cursor=9"));

    // Run B: 4 steps -> save -> resume -> 9 steps
    let ckpt_mid = dir.join("mid_4.ckpt");
    let ckpt_resumed = dir.join("resumed_9.ckpt");
    let out_mid = execute_tv_train_args(&[
        "tv-train".into(),
        "train".into(),
        "--dataset".into(),
        ds_str.clone(),
        "--total-steps".into(),
        "9".into(),
        "--steps".into(),
        "4".into(),
        "--seed".into(),
        "77".into(),
        "--save-ckpt".into(),
        ckpt_mid.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(out_mid.contains("global_step=4"));

    let out_res = execute_tv_train_args(&[
        "tv-train".into(),
        "train".into(),
        "--dataset".into(),
        ds_str,
        "--total-steps".into(),
        "9".into(),
        "--steps".into(),
        "9".into(),
        "--seed".into(),
        "77".into(),
        "--resume-ckpt".into(),
        ckpt_mid.to_string_lossy().to_string(),
        "--save-ckpt".into(),
        ckpt_resumed.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(out_res.contains("global_step=9"));
    assert!(out_res.contains("cursor=9"));

    // Compare weights, step, cursor between continuous N=9 and resumed 4->9.
    let c_cont = VersionedResumeCheckpoint::load_verified(&ckpt_cont, None, None).unwrap();
    let c_res = VersionedResumeCheckpoint::load_verified(&ckpt_resumed, None, None).unwrap();
    assert_eq!(c_cont.inner.global_step, c_res.inner.global_step);
    assert_eq!(c_cont.inner.sampler_cursor, c_res.inner.sampler_cursor);
    for (pid, w_a) in &c_cont.inner.master_weights {
        let w_b = c_res.inner.master_weights.get(pid).unwrap();
        assert!(
            l2_diff(w_a, w_b) <= 1e-6,
            "resumed weight diverged for {pid:?}"
        );
    }

    // Negative tests: truncated file, wrong model_sha256, wrong dataset_sha256 MUST fail.
    let trunc_path = dir.join("truncated.ckpt");
    let bytes = std::fs::read(&ckpt_mid).unwrap();
    std::fs::write(&trunc_path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(VersionedResumeCheckpoint::load_verified(&trunc_path, None, None).is_err());
    assert!(
        VersionedResumeCheckpoint::load_verified(&ckpt_mid, Some("wrong-model-sha"), None).is_err()
    );
    assert!(
        VersionedResumeCheckpoint::load_verified(&ckpt_mid, None, Some("wrong-data-sha")).is_err()
    );

    // Backward compatibility: legacy TVCKPT16 file MUST still load.
    let legacy_path = dir.join("legacy16.ckpt");
    let drv = HybridTrainerDriver::new(TrainerConfig::default(), 16, 8, 1);
    let legacy: TrainingCheckpoint = drv.to_checkpoint(0, 2);
    legacy.save_atomic(&legacy_path).unwrap();
    let loaded_legacy = VersionedResumeCheckpoint::load_verified(&legacy_path, None, None).unwrap();
    assert_eq!(loaded_legacy.schema_version, 1);
    assert_eq!(loaded_legacy.artifact_kind, TV_CKPT_KIND_RESUME);
    assert_eq!(loaded_legacy.inner.sampler_cursor, 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv06_export_and_verify_consume_candidates_pass_aa_bb_and_reject_ab_tamper_missing() {
    let dir = tmp_dir("tv06_export");
    let ds = dir.join("sec.jsonl");
    std::fs::write(
        &ds,
        "{\"sample_id\":1,\"event_group_id\":\"g1\",\"timestamp\":1,\"label\":1,\"payload\":\"ALERT sshd\"}\n",
    )
    .unwrap();
    let ds_str = ds.to_string_lossy().to_string();

    let cand_a = dir.join("cand_a.ckpt");
    let cand_b = dir.join("cand_b.ckpt");
    execute_tv_train_args(&[
        "tv-train".into(),
        "train".into(),
        "--dataset".into(),
        ds_str.clone(),
        "--steps".into(),
        "3".into(),
        "--seed".into(),
        "11".into(),
        "--save-ckpt".into(),
        cand_a.to_string_lossy().to_string(),
    ])
    .unwrap();
    execute_tv_train_args(&[
        "tv-train".into(),
        "train".into(),
        "--dataset".into(),
        ds_str,
        "--steps".into(),
        "7".into(),
        "--seed".into(),
        "22".into(),
        "--save-ckpt".into(),
        cand_b.to_string_lossy().to_string(),
    ])
    .unwrap();

    let exp_a = dir.join("export_a");
    let exp_b = dir.join("export_b");
    export_candidate_artifact(&cand_a, None, &exp_a, "run-a", "probe-1").unwrap();
    export_candidate_artifact(&cand_b, None, &exp_b, "run-b", "probe-1").unwrap();

    // A -> A passes, B -> B passes
    let va = verify_exported_candidate(&exp_a, None, Some(&cand_a)).unwrap();
    let vb = verify_exported_candidate(&exp_b, None, Some(&cand_b)).unwrap();
    assert!(va.probe_exact_match);
    assert!(vb.probe_exact_match);
    assert_ne!(va.candidate_sha256, vb.candidate_sha256);

    // A -> B mismatch MUST fail
    assert!(verify_exported_candidate(&exp_a, None, Some(&cand_b)).is_err());

    // Tampered weight byte MUST fail
    let tampered = dir.join("export_tampered");
    export_candidate_artifact(&cand_a, None, &tampered, "run-t", "probe-1").unwrap();
    let ckpt_file = tampered.join("candidate.ckpt");
    let mut b = std::fs::read(&ckpt_file).unwrap();
    let last = b.len() - 1;
    b[last] ^= 0xFF;
    std::fs::write(&ckpt_file, &b).unwrap();
    assert!(verify_exported_candidate(&tampered, None, None).is_err());

    // Missing artifact input & strict fallback refusal MUST fail
    assert!(verify_exported_candidate(&dir.join("nonexistent"), None, None).is_err());
    assert!(
        execute_tv_train_args(&["tv-train".into(), "verify".into(), "--strict".into()]).is_err()
    );
    assert!(
        execute_tv_train_args(&["tv-train".into(), "export".into(), "--strict".into()]).is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv07_real_eval_changes_with_0_vs_3_false_positives_and_rejects_empty_or_no_benign() {
    let dir = tmp_dir("tv07_eval");

    let build_ds = |fp_count: usize, benign_n: usize| -> String {
        let mut s = String::new();
        for i in 0..benign_n {
            let pred = usize::from(i < fp_count);
            let _ = writeln!(s, "{{\"label\":0,\"pred\":{pred}}}");
        }
        s
    };

    let p0 = dir.join("eval_0_3000.jsonl");
    let p3 = dir.join("eval_3_3000.jsonl");
    std::fs::write(&p0, build_ds(0, 3000)).unwrap();
    std::fs::write(&p3, build_ds(3, 3000)).unwrap();

    let r0 = run_real_classification_eval(&p0, None, 0.001).unwrap();
    let r3 = run_real_classification_eval(&p3, None, 0.001).unwrap();
    assert_eq!(r0.benign_total, 3000);
    assert_eq!(r0.false_positives, 0);
    assert!(r0.meets_gate);
    assert_eq!(r3.benign_total, 3000);
    assert_eq!(r3.false_positives, 3);
    assert!(!r3.meets_gate);
    assert!(r3.upper95_fpr > r0.upper95_fpr);

    // Empty file MUST fail.
    let p_empty = dir.join("empty.jsonl");
    std::fs::write(&p_empty, "").unwrap();
    assert!(run_real_classification_eval(&p_empty, None, 0.001).is_err());

    // Zero benign samples (only threats) MUST fail.
    let p_no_benign = dir.join("no_benign.jsonl");
    std::fs::write(&p_no_benign, "{\"label\":1,\"pred\":1}\n").unwrap();
    assert!(run_real_classification_eval(&p_no_benign, None, 0.001).is_err());

    // Generation eval without --model MUST fail (never reuse FPR verdict).
    let p_gen = dir.join("gen.jsonl");
    std::fs::write(&p_gen, "{\"prompt\":\"2+2=\",\"expected\":\"4\"}\n").unwrap();
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "eval".into(),
            "--dataset".into(),
            p_gen.to_string_lossy().to_string(),
            "--task".into(),
            "generation".into(),
        ])
        .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tv08_attention_oproj_lora_analytical_gradients_match_central_finite_differences() {
    use crate::rsi_lora_attn::{cache_last_gqa_oproj_inputs, last_oproj_lora_loss_and_grads};
    use crate::rsi_sft::MaskedSftSample;
    use tensvode_model_config::ModelConfig;
    use tensvode_model_core::HybridSecurityModel;

    // Tiny 2-layer pure GQA Transformer (no recurrent layers).
    let mut cfg = ModelConfig::tier0_micro_sec_hybrid();
    cfg.vocab_size = 32;
    cfg.hidden_dim = 16;
    cfg.num_q_heads = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.ffn_dim = 24;
    cfg.num_gqa_layers = 2;
    cfg.num_recurrent_layers = 0;

    let model = HybridSecurityModel::from_config_deterministic(cfg, 0x1234_5678).unwrap();
    let sample = MaskedSftSample {
        sample_id: "fd-test".to_string(),
        input_ids: vec![1, 5, 9, 12, 3],
        target_ids: vec![None, None, Some(12), Some(3), Some(7)],
        supervised_tokens: 3,
        truncated: false,
        truncated_tokens: 0,
    };
    let batches = cache_last_gqa_oproj_inputs(&model, &[sample]).unwrap();
    let batch = &batches[0];

    let q_dim = 16_usize;
    let h_dim = 16_usize;
    let rank = 2_usize;
    let scaling = 2.0_f32;
    let mut lora_a: Vec<f32> = (0..(q_dim * rank))
        .map(|i| ((i as f32) * 0.13 - 1.5).sin() * 0.25)
        .collect();
    let mut lora_b: Vec<f32> = (0..(rank * h_dim))
        .map(|i| ((i as f32) * 0.19 - 0.7).cos() * 0.25)
        .collect();

    let (_base_loss, grad_a, grad_b) =
        last_oproj_lora_loss_and_grads(&model, batch, &lora_a, &lora_b, rank, scaling).unwrap();

    let eps = 1e-3_f32;
    for idx in [0_usize, 5, 17, 31] {
        let orig = lora_a[idx];
        lora_a[idx] = orig + eps;
        let (lp, _, _) =
            last_oproj_lora_loss_and_grads(&model, batch, &lora_a, &lora_b, rank, scaling).unwrap();
        lora_a[idx] = orig - eps;
        let (lm, _, _) =
            last_oproj_lora_loss_and_grads(&model, batch, &lora_a, &lora_b, rank, scaling).unwrap();
        lora_a[idx] = orig;
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        assert!(
            (f64::from(grad_a[idx]) - fd).abs() < 1e-3,
            "grad_a[{idx}] analytic={} fd={fd}",
            grad_a[idx]
        );
    }
    for idx in [0_usize, 7, 16, 30] {
        let orig = lora_b[idx];
        lora_b[idx] = orig + eps;
        let (lp, _, _) =
            last_oproj_lora_loss_and_grads(&model, batch, &lora_a, &lora_b, rank, scaling).unwrap();
        lora_b[idx] = orig - eps;
        let (lm, _, _) =
            last_oproj_lora_loss_and_grads(&model, batch, &lora_a, &lora_b, rank, scaling).unwrap();
        lora_b[idx] = orig;
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        assert!(
            (f64::from(grad_b[idx]) - fd).abs() < 1e-3,
            "grad_b[{idx}] analytic={} fd={fd}",
            grad_b[idx]
        );
    }
}
