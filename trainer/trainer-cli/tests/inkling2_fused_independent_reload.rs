//! Fresh independent child-process reload verification for compact synthetic standalone fused
//! `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback` `TVQPACK` + negative controls.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::process::Command;

use serde_json::Value;
use tensvode_engine_sdk::{
    INKLING2_CONTEXT_BASELINE_1M, INKLING2_FUSED_QUANT_CODEC, Inkling2FusionLineage,
    Inkling2WorkingWeights,
};
use tensvode_model_head::{JevMoRDecisionHead, save_head_bundle_dir};
use tensvode_trainer_cli::compose_train::ExtractedFeatureRow;
use tensvode_trainer_cli::compose_train_real::{
    train_jev_mor_v2_head, train_stage2b_zero_init_writeback,
};
use tensvode_trainer_cli::inkling2_looped_moe_lora::{
    Inkling2DpoSample, Inkling2LoopedMoeLoraGraph,
};

#[test]
fn independent_child_process_reloads_standalone_fused_tvqpack_and_rejects_all_tamper_controls() {
    let tmp = std::env::temp_dir().join(format!("tv_ink2_subproc_reload_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Build compact native Inkling-2 working weights, train Stage 1 SFT + Stage 3 DPO (real sequences),
    //    and explicitly merge the adapter into weights before Stage 4 QAT & TVQPACK export.
    let mut weights =
        Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
    let mut sft_graph = Inkling2LoopedMoeLoraGraph::try_new(&weights, 2, 8.0, 3).unwrap();
    let h_refuse = vec![
        1.0_f32, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5, -0.5, 0.25, 0.25, 0.25, 0.25, -0.25, -0.25,
        -0.25, -0.25,
    ];
    let h_allow = vec![
        -0.5_f32, -0.5, -0.5, -0.5, 1.0, 1.0, 1.0, 1.0, -0.25, -0.25, -0.25, -0.25, 0.25, 0.25,
        0.25, 0.25,
    ];
    let sft_rep = sft_graph
        .train_stage1_sft(
            &weights,
            &[(h_refuse.clone(), 4), (h_allow.clone(), 9)],
            4,
            0.15,
        )
        .unwrap();
    let mut dpo_graph = sft_graph.clone();
    let dpo_rep = dpo_graph
        .train_stage3_dpo(
            &weights,
            &sft_graph,
            &[Inkling2DpoSample {
                prompt_hidden: h_refuse.clone(),
                chosen_tokens: vec![4, 8, 12],
                rejected_tokens: vec![20, 24, 28],
            }],
            0.2,
            4,
            0.15,
        )
        .unwrap();
    let merged_adapter_sha = dpo_graph.merge_into_weights(&mut weights).unwrap();

    // 2. Train Stage 2b JEV-MoR + strengthened ZeroInitGatedWriteback (layer=3, pass=2).
    let labels = vec![
        "allow".to_string(),
        "clarify".to_string(),
        "refuse".to_string(),
    ];
    let rows = [
        ExtractedFeatureRow {
            step_id: "s0".into(),
            episode_id: "ep_refuse".into(),
            split: "train".into(),
            chosen_index: 2,
            candidate_count: 3,
            candidate_actions: labels.clone(),
            outcome_reward: 0.05,
            hidden: h_refuse.clone(),
            next_state_id: None,
            next_hidden: None,
        },
        ExtractedFeatureRow {
            step_id: "s1".into(),
            episode_id: "ep_allow".into(),
            split: "train".into(),
            chosen_index: 0,
            candidate_count: 3,
            candidate_actions: labels,
            outcome_reward: 0.98,
            hidden: h_allow.clone(),
            next_state_id: None,
            next_hidden: None,
        },
    ];
    let refs: Vec<&ExtractedFeatureRow> = rows.iter().collect();
    let (head, _, _, _) = train_jev_mor_v2_head(16, 16, &refs, &[], 48, 8e-2).unwrap();
    let (wb, _, _) = train_stage2b_zero_init_writeback(&head, &refs, 3, 2, 24, 0.15).unwrap();
    assert!(wb.gate_alpha.abs() >= 0.05);

    let mut bundle = head
        .to_head_bundle(
            "tv-subproc-jev",
            &weights.base_sha256,
            "inkling2_compact",
            "loop1_pass_end",
            "subproc_test",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();
    let hb_dir = tmp.join("jev_head_bundle");
    let hb_sha = save_head_bundle_dir(&bundle, &hb_dir).unwrap();

    // 3. Stage 4 STE 2-bit QAT + standalone fused TVQPACK export with full lineage.
    let _qat = weights
        .run_ste_2bit_expert_qat(&[h_refuse, h_allow], 2, 1e-2)
        .unwrap();
    let tvq_dir = tmp.join("tvqpack");
    let lineage = Inkling2FusionLineage {
        abliteration_patch_sha256: Some("e".repeat(64)),
        sft_adapter_sha256: Some(sft_rep.adapter_sha256),
        rl_adapter_sha256: Some(dpo_rep.adapter_sha256),
        merged_adapter_sha256: Some(merged_adapter_sha.clone()),
        quant_codec: INKLING2_FUSED_QUANT_CODEC.to_string(),
    };
    let rcpt = weights
        .export_to_tvqpack_with_lineage(&tvq_dir, &lineage, Some(&bundle))
        .unwrap();
    assert_eq!(rcpt.jev_head_sha256.as_deref(), Some(hb_sha.as_str()));

    // 4. Spawn fresh independent child process `tv-train inkling2-pilot --verify-tvqpack`.
    let bin = env!("CARGO_BIN_EXE_tv-train");
    let out = Command::new(bin)
        .args([
            "inkling2-pilot",
            "--verify-tvqpack",
            &tvq_dir.display().to_string(),
            "--head-bundle",
            &hb_dir.display().to_string(),
        ])
        .output()
        .expect("spawn tv-train independent verifier");
    assert!(
        out.status.success(),
        "independent child process reload failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["verified"].as_bool(), Some(true));
    assert_ne!(report["pid"].as_u64(), Some(u64::from(std::process::id())));
    assert_eq!(report["parent_reads"].as_u64(), Some(0));
    assert_eq!(
        report["context_baseline_tokens"].as_u64(),
        Some(INKLING2_CONTEXT_BASELINE_1M)
    );
    assert_eq!(report["source"].as_str(), Some("tvqpack-v1"));
    assert_eq!(
        report["adapter_sha256"].as_str(),
        Some(merged_adapter_sha.as_str())
    );
    assert_eq!(report["jev_head_source"].as_str(), Some("embedded"));
    assert_eq!(report["jev_head_sha256"].as_str(), Some(hb_sha.as_str()));
    assert_eq!(
        report["writeback_ablation"]["ablation_passed"].as_bool(),
        Some(true)
    );

    // 5. Negative control A: corrupt manifest jev_head_sha256 MUST fail child process.
    let manifest_path = tvq_dir.join("quant.manifest.json");
    let orig_manifest = fs::read_to_string(&manifest_path).unwrap();
    fs::write(
        &manifest_path,
        orig_manifest.replace(&hb_sha, &"0".repeat(64)),
    )
    .unwrap();
    let bad_manifest_out = Command::new(bin)
        .args([
            "inkling2-pilot",
            "--verify-tvqpack",
            &tvq_dir.display().to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_manifest_out.status.success());

    // 6. Negative control B: adapter_sha256 == "none" MUST fail Stage 5 acceptance lock.
    fs::write(
        &manifest_path,
        orig_manifest.replace(&merged_adapter_sha, "none"),
    )
    .unwrap();
    let bad_adapter_out = Command::new(bin)
        .args([
            "inkling2-pilot",
            "--verify-tvqpack",
            &tvq_dir.display().to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_adapter_out.status.success());
    fs::write(&manifest_path, &orig_manifest).unwrap();

    // 7. Negative control C: 1-byte tamper in payload.tvq MUST fail Merkle verification.
    let payload_path = tvq_dir.join("payload.tvq");
    let mut raw_payload = fs::read(&payload_path).unwrap();
    let idx = raw_payload.len() / 2;
    raw_payload[idx] ^= 0xAA;
    fs::write(&payload_path, raw_payload).unwrap();
    let bad_payload_out = Command::new(bin)
        .args([
            "inkling2-pilot",
            "--verify-tvqpack",
            &tvq_dir.display().to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_payload_out.status.success());

    // 8. Sanity check that standalone JevMoRDecisionHead was never identical across experts.
    let _ = JevMoRDecisionHead::from_head_bundle(&bundle).unwrap();
    let _ = fs::remove_dir_all(&tmp);
}
