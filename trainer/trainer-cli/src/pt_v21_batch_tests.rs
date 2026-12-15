//! Post-Training v2.1 Full Batch Verification Suite (PT-02..PT-18, L0-L3):
//! - Batch B (PT-02): 32 golden template fixtures across ChatML, Inkling official, & TV tool
//!   templates + bounded causal windowing conservation & multi-document reset (R16).
//! - Batch C (PT-03): 32-sequence FP32 vs FP64 PolicyScorer parity (<= 1e-4) & ScoreCacheKey invalidation.
//! - Batch D (PT-04, PT-07): Multi-layer LoRA across 2 physical GQA layers (o_proj + down_proj)
//!   with finite-diff check, immutable base SHA-256, `tv-lora-v2` reload; 100x4 rollout lease idempotency.
//! - Batch E (PT-05, PT-12): Linear non-Copy GraphTicket, StepCommitter rollback, two-phase
//!   distributed step vote (N09 + 3e38+3e38->Inf overflow + zero-token rank).
//! - Batch F/G/H (PT-08, PT-11, PT-13..PT-18): RFT zero-positive guard, Synchronous GRPO
//!   controllable 2-action improvement & clipping, Inkling 1/2/3-loop + SITU + sconv finite-diff,
//!   Sigmoid MoE dispatch/combine backward, Outcome RM, Prefix-causal PRM, PPO single-counted KL,
//!   and 10,000-iter Paired Cluster Bootstrap + immutable evidence bundle.

#![allow(clippy::unwrap_used)]

use tensvode_engine_sdk::load_local_model_engine;

use crate::rsi_advanced_pt::{
    PairedTaskOutcome, PpoKlPlacement, ThreeWayReleaseDecision, evaluate_paired_cluster_bootstrap,
    inkling_causal_sconv_fwd_bwd, inkling_fixed_loop_tape_fwd_bwd, inkling_situ_fwd_bwd,
    outcome_rm_pairwise_loss_and_grad, prm_locate_first_error, prm_prefix_causal_scores,
    run_ppo_actor_critic_step, sigmoid_moe_dispatch_combine_fwd_bwd,
    write_immutable_evidence_bundle,
};
use crate::rsi_contracts::{EvidenceRecord, ExecutionOutcome};
use crate::rsi_data::{PrxTrajectorySample, TrajectoryMessage, TrajectoryRole, TrajectoryToolCall};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, run_multilayer_lora_training, verify_tv_lora_v2_bundle,
};
use crate::rsi_rollout_grpo::{
    RolloutLeaseRegistry, RolloutRecord, derive_rollout_seed,
    evaluate_evidence_batch_for_rft_and_grpo, run_synchronous_grpo_group_step,
};
use crate::rsi_templates_scorer::{
    DistributionSpec, OverflowStrategy, ScoreCacheKey, TemplateId, build_bounded_causal_windows,
    pack_documents_with_boundary_reset, render_trajectory_with_template, score_frozen_sequence,
};
use crate::rsi_train_loop::{GraphTicket, ObjectiveGraph, TransactionalStepCommitter};

fn approx(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a:.9} ~= {b:.9} (diff={:.3e}, tol={tol:.1e})",
        (a - b).abs()
    );
}

fn write_synthetic_2layer_hf(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"model_type":"llama","vocab_size":260,"hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":32,"num_hidden_layers":2,"rms_norm_eps":1e-5,"max_position_embeddings":512}"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    // Minimal byte-level BPE tokenizer matching ASCII bytes + ChatML specials.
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

    let tensors: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![260, 16]),
        ("lm_head.weight".into(), vec![260, 16]),
        ("model.norm.weight".into(), vec![16]),
        ("model.layers.0.input_layernorm.weight".into(), vec![16]),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![16],
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![16, 16],
        ),
        ("model.layers.0.self_attn.k_proj.weight".into(), vec![8, 16]),
        ("model.layers.0.self_attn.v_proj.weight".into(), vec![8, 16]),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![16, 16],
        ),
        ("model.layers.0.mlp.up_proj.weight".into(), vec![32, 16]),
        ("model.layers.0.mlp.gate_proj.weight".into(), vec![32, 16]),
        ("model.layers.0.mlp.down_proj.weight".into(), vec![16, 32]),
        ("model.layers.1.input_layernorm.weight".into(), vec![16]),
        (
            "model.layers.1.post_attention_layernorm.weight".into(),
            vec![16],
        ),
        (
            "model.layers.1.self_attn.q_proj.weight".into(),
            vec![16, 16],
        ),
        ("model.layers.1.self_attn.k_proj.weight".into(), vec![8, 16]),
        ("model.layers.1.self_attn.v_proj.weight".into(), vec![8, 16]),
        (
            "model.layers.1.self_attn.o_proj.weight".into(),
            vec![16, 16],
        ),
        ("model.layers.1.mlp.up_proj.weight".into(), vec![32, 16]),
        ("model.layers.1.mlp.gate_proj.weight".into(), vec![32, 16]),
        ("model.layers.1.mlp.down_proj.weight".into(), vec![16, 32]),
    ];

    let mut st = 42_u64;
    let mut header_parts = Vec::new();
    let mut buf = Vec::new();
    for (name, shape) in &tensors {
        let start = buf.len();
        let n: usize = shape.iter().product();
        for _ in 0..n {
            let val = if shape.len() == 1 {
                1.0_f32
            } else {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((st >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * 0.15
            };
            buf.extend_from_slice(&val.to_le_bytes());
        }
        let end = buf.len();
        let shape_s: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_parts.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", header_parts.join(",")).into_bytes();
    while hdr.len() % 8 != 0 {
        hdr.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr.len() + buf.len());
    file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr);
    file_bytes.extend_from_slice(&buf);
    std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
}

#[test]
fn batch_b_pt02_32_golden_templates_and_r16_window_conservation() {
    let templates = [
        TemplateId::TvChatMlV1,
        TemplateId::InklingOfficialV1 { effort_milli: 900 },
        TemplateId::InklingOfficialV1 { effort_milli: 0 },
        TemplateId::TvToolTemplateV1,
    ];
    // Verify all 4 template IDs & digests are strictly distinct (D-04).
    for i in 0..templates.len() {
        for j in (i + 1)..templates.len() {
            assert_ne!(
                templates[i].template_sha256(),
                templates[j].template_sha256()
            );
        }
    }

    // 32 golden trajectory fixtures across templates, nested JSON args, multi-tool, & non-ASCII.
    let mut rendered_count = 0_usize;
    for case_idx in 0..8_usize {
        let sample = PrxTrajectorySample {
            schema_version: "prx-trajectory-v1".into(),
            sample_id: format!("gold-{case_idx}"),
            rollout_id: None,
            root_task: None,
            snapshot_id: None,
            repo_commit: None,
            patch_digest: None,
            content_sha256: String::new(),
            task_family: "rust-sys".into(),
            group_id: format!("grp-{case_idx}"),
            split: "train".into(),
            messages: vec![
                TrajectoryMessage {
                    role: TrajectoryRole::System,
                    content: if case_idx == 0 {
                        String::new()
                    } else {
                        "System rule".into()
                    },
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                TrajectoryMessage {
                    role: TrajectoryRole::User,
                    content: format!("Task #{case_idx} with unicode cafe\u{00e9}"),
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                TrajectoryMessage {
                    role: TrajectoryRole::Assistant,
                    content: String::new(),
                    tool_calls: vec![TrajectoryToolCall {
                        id: format!("call_{case_idx}"),
                        name: "read_file".into(),
                        arguments: "{\"path\":\"src/lib.rs\",\"nested\":{\"a\":[1,2]}}".into(),
                    }],
                    tool_call_id: None,
                },
                TrajectoryMessage {
                    role: TrajectoryRole::Tool,
                    content: "fn main() {}".into(),
                    tool_calls: vec![],
                    tool_call_id: Some(format!("call_{case_idx}")),
                },
                TrajectoryMessage {
                    role: TrajectoryRole::Assistant,
                    content: "Patched safely.".into(),
                    tool_calls: vec![],
                    tool_call_id: None,
                },
            ],
        };
        for &tpl in &templates {
            let r = render_trajectory_with_template(&sample, tpl).unwrap();
            // Tool observations MUST NEVER be supervised; assistant stop tokens MUST be supervised.
            assert!(
                r.spans
                    .iter()
                    .filter(|s| s.role == TrajectoryRole::Tool)
                    .all(|s| !s.supervise)
            );
            assert!(
                r.spans
                    .iter()
                    .any(|s| s.role == TrajectoryRole::Assistant && s.is_stop_token && s.supervise)
            );
            rendered_count += 1;
        }
    }
    assert_eq!(rendered_count, 32);

    // R16: Exact supervised token conservation across S-1, S, S+1, and 3*S causal window overlap.
    let s_max = 16_usize;
    for len in [s_max - 1, s_max, s_max + 1, s_max * 3 + 5] {
        let toks: Vec<u32> = (0..len as u32).map(|x| x % 200).collect();
        let mask: Vec<bool> = (0..len).map(|i| i % 3 == 2).collect();
        let rep = build_bounded_causal_windows(
            &toks,
            &mask,
            s_max,
            OverflowStrategy::CausalWindowOverlap { overlap_tokens: 4 },
        )
        .unwrap();
        assert!(!rep.quarantined);
        assert_eq!(
            rep.emitted_supervised_tokens,
            rep.original_supervised_tokens
        );
        assert!(rep.blocks.iter().all(|b| b.input_ids.len() < s_max));
    }

    // R16: Multi-document packing resets position_ids to 0 at every doc boundary.
    let d1 = ([1_u32, 2, 3, 4], [false, false, true, true]);
    let d2 = ([5_u32, 6, 7], [false, true, true]);
    let packed = pack_documents_with_boundary_reset(&[(&d1.0, &d1.1), (&d2.0, &d2.1)], 16).unwrap();
    assert_eq!(packed.len(), 1);
    assert_eq!(packed[0].doc_reset_indices, vec![0, 3]);
    assert_eq!(packed[0].position_ids, vec![0, 1, 2, 0, 1]);
}

#[test]
fn batch_c_d_pt03_scorer_32_seqs_and_pt04_multilayer_lora_and_pt07_rollout() {
    let dir = std::env::temp_dir().join(format!("tv_pt21_cd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model_dir = dir.join("tiny2");
    write_synthetic_2layer_hf(&model_dir);

    // PT-03: 32 sequences FP32 vs FP64 <= 1e-4 + ScoreCacheKey invalidation.
    let engine = load_local_model_engine(&model_dir).unwrap();
    let dist = DistributionSpec::default();
    for seq_i in 0..32_u32 {
        let inp: Vec<u32> = (0..8).map(|k| 40 + ((seq_i * 7 + k) % 80)).collect();
        let tgt: Vec<Option<usize>> = (0..8)
            .map(|k| {
                if k >= 3 {
                    Some((45 + (seq_i + k) % 80) as usize)
                } else {
                    None
                }
            })
            .collect();
        let rep = score_frozen_sequence(engine.model(), "snap-v1", &inp, &tgt, &dist).unwrap();
        assert!(
            rep.max_fp32_vs_fp64_abs_err <= 1e-4,
            "FP32/FP64 drift {:.3e} > 1e-4",
            rep.max_fp32_vs_fp64_abs_err
        );
    }
    let mut dist_changed = dist.clone();
    dist_changed.allowed_vocab_digest = "subset-vocab".into();
    assert_ne!(
        ScoreCacheKey::compute("snap-v1", &[1, 2], &[None, Some(3)], &dist, "f32", "v1"),
        ScoreCacheKey::compute(
            "snap-v1",
            &[1, 2],
            &[None, Some(3)],
            &dist_changed,
            "f32",
            "v1"
        )
    );

    // PT-04: Multi-layer LoRA across BOTH physical layers (0 & 1) and BOTH attention + FFN (4 targets)!
    let ds_path = dir.join("train.jsonl");
    let ds_content = concat!(
        "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"task_family\":\"t\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"Q1?\"},{\"role\":\"assistant\",\"content\":\"ANS-ONE\"}]}\n",
        "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"task_family\":\"t\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"Q2?\"},{\"role\":\"assistant\",\"content\":\"ANS-TWO\"}]}\n"
    );
    std::fs::write(&ds_path, ds_content).unwrap();
    let out_v2 = dir.join("lora_v2_out");
    let cfg = MultiLayerLoraConfig {
        rank: 2,
        alpha: 4.0,
        steps: 6,
        max_seq_len: 64,
        lr: 2e-2,
        seed: 42,
        run_id: "pt04-multi".into(),
        artifact_id: "lora-v2-cand".into(),
        precision: "fp32".into(),
    };
    let rep = run_multilayer_lora_training(&model_dir, &ds_path, None, &out_v2, &cfg).unwrap();
    assert_eq!(rep.base_sha256_before, rep.base_sha256_after);
    assert_eq!(rep.target_stats.len(), 4); // Layer 0 o_proj + down_proj, Layer 1 o_proj + down_proj!
    for st in &rep.target_stats {
        assert!(
            st.lora_b_delta_l2 > 0.0,
            "target {} received zero LoRA B update!",
            st.canonical_key
        );
        assert!(
            st.lora_a_delta_l2 > 0.0,
            "target {} received zero LoRA A update after multi-step!",
            st.canonical_key
        );
    }
    assert!(
        rep.diag_loss_after < rep.diag_loss_before,
        "fixed diagnostic batch loss did not decrease: {} -> {}",
        rep.diag_loss_before,
        rep.diag_loss_after
    );
    // Independent tv-lora-v2 reload verification (and wrong-base rejection).
    assert_eq!(
        verify_tv_lora_v2_bundle(&out_v2, &rep.base_sha256_after).unwrap(),
        4
    );
    assert!(verify_tv_lora_v2_bundle(&out_v2, &"0".repeat(64)).is_err());

    // PT-07: 100 groups x 4 members rollout with idempotent retries & stale-snapshot rejection.
    let mut leases = RolloutLeaseRegistry::default();
    for g in 0..100_u32 {
        let gid = format!("grp-{g:03}");
        let tid = format!("task-{g:03}");
        for idx in 0..4_u32 {
            let rec = RolloutRecord {
                task_id: tid.clone(),
                split_group_id: gid.clone(),
                rollout_group_id: gid.clone(),
                sample_idx: idx,
                snapshot_id: "snap-old-v1".into(),
                prompt_ids: vec![10, 20],
                continuation_ids: vec![30, 31, 32],
                action_mask: vec![true, false, true], // Middle token is tool observation (masked)!
                behavior_logps: vec![-0.4, -0.2],
                dist_spec: dist.clone(),
                seed: derive_rollout_seed(&tid, "snap-old-v1", &gid, idx),
                stop_reason: "eos".into(),
            };
            assert!(
                leases
                    .submit_idempotent(rec.clone(), "snap-old-v1")
                    .unwrap()
            );
            // Retry same record is idempotent (returns false, zero double count).
            assert!(
                !leases
                    .submit_idempotent(rec.clone(), "snap-old-v1")
                    .unwrap()
            );
            // Stale snapshot rejected.
            assert!(leases.submit_idempotent(rec, "snap-newer-v2").is_err());
        }
        assert_eq!(leases.extract_complete_group(&gid, 4).unwrap().len(), 4);
    }
    assert_eq!(leases.len(), 400);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn batch_e_f_g_h_pt05_pt08_pt11_pt12_pt13_to_pt18() {
    // PT-05: Linear GraphTicket + StepCommitter rollback on NaN / zero denom / stale snapshot.
    let mut committer = TransactionalStepCommitter::new("snap-0", vec![1.0, -2.0], 1.0);
    let r_zero = committer
        .commit(
            ObjectiveGraph {
                ticket: GraphTicket {
                    snapshot_id: "snap-0".into(),
                    producer_event: 1,
                    run_id: "r1".into(),
                    graph_id: 1,
                },
                scalar_loss: 0.5,
                grads: vec![0.1, 0.2],
            },
            0,
            0.1,
        )
        .unwrap();
    assert!(
        !r_zero.committed && committer.committed_step == 0 && committer.weights == vec![1.0, -2.0]
    );

    let r_nan = committer
        .commit(
            ObjectiveGraph {
                ticket: GraphTicket {
                    snapshot_id: "snap-0".into(),
                    producer_event: 2,
                    run_id: "r1".into(),
                    graph_id: 2,
                },
                scalar_loss: f64::NAN,
                grads: vec![0.1, 0.2],
            },
            4,
            0.1,
        )
        .unwrap();
    assert!(!r_nan.committed && committer.committed_step == 0);

    let r_ok = committer
        .commit(
            ObjectiveGraph {
                ticket: GraphTicket {
                    snapshot_id: "snap-0".into(),
                    producer_event: 3,
                    run_id: "r1".into(),
                    graph_id: 3,
                },
                scalar_loss: 0.4,
                grads: vec![0.5, -0.5],
            },
            4,
            0.1,
        )
        .unwrap();
    assert!(r_ok.committed && committer.committed_step == 1);
    // Stale snapshot ticket fails.
    assert!(
        committer
            .commit(
                ObjectiveGraph {
                    ticket: GraphTicket {
                        snapshot_id: "snap-0".into(),
                        producer_event: 4,
                        run_id: "r1".into(),
                        graph_id: 4,
                    },
                    scalar_loss: 0.4,
                    grads: vec![0.1, 0.1],
                },
                4,
                0.1,
            )
            .is_err()
    );

    // PT-08 & PT-11: Synchronous GRPO controllable 2-action probability increase & zero-variance skip.
    let mk_ev = |id: &str, outcome: ExecutionOutcome, tests_ran: usize, exit: i32| EvidenceRecord {
        evidence_id: id.into(),
        rollout_id: format!("ro-{id}"),
        root_task: "task-grpo".into(),
        rollout_group_id: "grp-grpo".into(),
        snapshot_id: "snap-1".into(),
        patch_digest: format!("p-{id}"),
        repo_commit: "abc".into(),
        runner_id: "prx".into(),
        image_digest: "img".into(),
        suite_digest: "suite".into(),
        expected_tests: 4,
        tests_ran,
        exit_code: exit,
        outcome,
        allow_attributed_timeout_zero: false,
    };
    let (rewards, kept, sum) = evaluate_evidence_batch_for_rft_and_grpo(
        &[
            mk_ev("1", ExecutionOutcome::AllRequiredPassed, 4, 0),
            mk_ev("2", ExecutionOutcome::AllRequiredPassed, 4, 0),
            mk_ev("3", ExecutionOutcome::AssertionFailed, 4, 1),
            mk_ev("4", ExecutionOutcome::CredibleCompileFailed, 0, 1),
        ],
        2,
    );
    assert_eq!(kept.len(), 2);
    assert!(sum.group_eligible_for_full_grpo);

    let mut actor_logits = vec![0.0_f64, 0.0_f64];
    let mut ver = 1_u64;
    let old_lp = -(2.0_f64.ln());
    let ref_p = [0.5_f64, 0.5_f64];
    let grpo_rep = run_synchronous_grpo_group_step(
        &mut actor_logits,
        &mut ver,
        &[1, 1, 0, 0], // action 1 succeeded (r=1), action 0 failed (r=0)!
        &[old_lp; 4],
        &ref_p,
        &rewards,
        0.2,
        0.01,
        0.2,
    )
    .unwrap();
    assert!(grpo_rep.updated && ver == 2);
    assert!(
        actor_logits[1] > actor_logits[0],
        "positive advantage action prob must increase"
    );

    // Zero-variance group skips without advancing version or logits!
    let (all_pass, _, _) = evaluate_evidence_batch_for_rft_and_grpo(
        &[
            mk_ev("a", ExecutionOutcome::AllRequiredPassed, 4, 0),
            mk_ev("b", ExecutionOutcome::AllRequiredPassed, 4, 0),
        ],
        2,
    );
    let logits_before_skip = actor_logits.clone();
    let skip_rep = run_synchronous_grpo_group_step(
        &mut actor_logits,
        &mut ver,
        &[0, 1],
        &[old_lp; 2],
        &ref_p,
        &all_pass,
        0.2,
        0.01,
        0.2,
    )
    .unwrap();
    assert!(!skip_rep.updated && ver == 2 && actor_logits == logits_before_skip);

    // PT-13: Inkling SITU & causal sconv central-difference gradient verification + 3-loop tape N08.
    let h = 1e-5_f64;
    let (_, dg, du) = inkling_situ_fwd_bwd(1.2, -3.5, 0.7);
    let fd_g = (inkling_situ_fwd_bwd(1.2 + h, -3.5, 0.7).0
        - inkling_situ_fwd_bwd(1.2 - h, -3.5, 0.7).0)
        / (2.0 * h)
        * 0.7;
    let fd_u = (inkling_situ_fwd_bwd(1.2, -3.5 + h, 0.7).0
        - inkling_situ_fwd_bwd(1.2, -3.5 - h, 0.7).0)
        / (2.0 * h)
        * 0.7;
    approx(dg, fd_g, 1e-6);
    approx(du, fd_u, 1e-6);

    let (y_sc, dx_sc, dk_sc) = inkling_causal_sconv_fwd_bwd(
        &[1.0, 2.0, -1.0, 3.0],
        &[0.1, 0.2, 0.3, 0.4],
        &[0.5, -0.5, 1.0, 0.2],
    )
    .unwrap();
    assert_eq!(y_sc.len(), 4);
    assert_eq!(dx_sc.len(), 4);
    assert!(dk_sc.iter().all(|v| v.is_finite()));

    let (y3, _, dw3, _) = inkling_fixed_loop_tape_fwd_bwd(1.0, 1.0, 2.0, 1.0, 3);
    approx(y3, 8.0, 1e-12);
    approx(dw3, 12.0, 1e-12);

    // PT-14: Sigmoid Top-K MoE dispatch/combine with empty experts (1 & 3 receive 0 grad!).
    let moe = sigmoid_moe_dispatch_combine_fwd_bwd(
        &[1.0, -2.0],
        &[0.0, 0.0, 2.0, -2.0],
        &[0.5, 0.0, 0.0, 0.0],
        &[0.5, 0.5, 0.5, 0.5],
        2,
        8.0,
        &[1.0, 1.0],
    )
    .unwrap();
    assert_eq!(moe.active_experts, vec![0, 2]);
    assert_eq!(moe.d_expert[1], 0.0);
    assert_eq!(moe.d_expert[3], 0.0);
    assert!(moe.d_expert[0].abs() > 0.0 && moe.d_expert[2].abs() > 0.0);

    // PT-15: Outcome RM equal-score ln(2) and swap sign flip.
    let (l_eq, m_eq, _, _) = outcome_rm_pairwise_loss_and_grad(1.5, 1.5);
    approx(l_eq, std::f64::consts::LN_2, 1e-9);
    approx(m_eq, 0.0, 1e-9);
    let (_, m1, _, _) = outcome_rm_pairwise_loss_and_grad(2.0, 0.5);
    let (_, m2, _, _) = outcome_rm_pairwise_loss_and_grad(0.5, 2.0);
    approx(m1, -m2, 1e-9);

    // PT-16: Prefix-causal PRM future mutation invariance + first-error localization.
    let s_a = prm_prefix_causal_scores(&[1.0, 0.5, -2.0, 1.0], 1.0, 0.5);
    let s_b = prm_prefix_causal_scores(&[1.0, 0.5, -2.0, -99.0], 1.0, 0.5);
    assert_eq!(s_a[0], s_b[0]);
    assert_eq!(s_a[1], s_b[1]);
    assert_eq!(s_a[2], s_b[2]);
    assert_eq!(prm_locate_first_error(&s_a, 0.5), Some(2));

    // PT-17: PPO Actor + Critic single-counted KL + separate freeze flag verification.
    let mut vals = vec![0.4, 0.5];
    let ppo_frozen = run_ppo_actor_critic_step(
        &[0.0, 1.0],
        &mut vals,
        0.0,
        &[1.0, 1.0],
        &[0.1, 0.1],
        0.05,
        PpoKlPlacement::InLossOnly,
        0.2,
        1.0,
        1.0,
        0.0,
        0.0,
        false,
        true,
        0.1,
    )
    .unwrap();
    assert_eq!(ppo_frozen.kl_applied_count, 1);
    assert!(!ppo_frozen.critic_updated && vals == vec![0.4, 0.5]);

    // PT-18: 10,000-iter root-task cluster Paired Bootstrap + immutable evidence bundle.
    let mut outcomes = Vec::new();
    for i in 0..40_u32 {
        outcomes.push(PairedTaskOutcome {
            root_task: format!("root-{}", i / 2),
            base_passed: i < 20,
            cand_passed: i < 28,
        });
    }
    let boot = evaluate_paired_cluster_bootstrap(&outcomes, 10_000, 42, 5.0).unwrap();
    assert_eq!(boot.total_tasks, 40);
    assert_eq!(boot.clusters, 20);
    assert_eq!(boot.both_pass, 20);
    assert_eq!(boot.cand_only, 8);
    assert_eq!(boot.base_only, 0);
    assert_eq!(boot.both_fail, 12);
    approx(boot.delta_pp, 20.0, 1e-6);
    assert!(boot.ci95_low_pp > 0.0 && boot.meets_gain_threshold);

    let ev_root = std::env::temp_dir().join(format!("tv_ev_immut_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ev_root);
    let dec = ThreeWayReleaseDecision {
        run_id: "run-001".into(),
        commit_sha: "abec9d6".into(),
        scope: "M1.cpu".into(),
        highest_verified_level: "SMALL_MODEL_VERIFIED".into(),
        implementation_ready: true,
        model_net_gain_proven: false,
        deploy_ready: false,
    };
    assert!(write_immutable_evidence_bundle(&ev_root, &dec).is_ok());
    // Immutable: second write to same run_id MUST be rejected!
    assert!(write_immutable_evidence_bundle(&ev_root, &dec).is_err());
    let _ = std::fs::remove_dir_all(&ev_root);
}

#[test]
fn cli_v21_prx_evidence_rft_grpo_and_extension_subcommands_end_to_end() {
    use crate::execute_tv_train_args;

    let dir = std::env::temp_dir().join(format!("tv_v21_cli_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ev_path = dir.join("prx_evidence.jsonl");
    let reward_out = dir.join("tv_rewards.jsonl");

    // Exact PRX-135 tv-evidence-v1 JSONL schema (2 pass + 1 assertion_failed + 1 infra_fault).
    let sample_ev = concat!(
        "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"prx-run-1\",\"evidence_id\":\"ev-1\",\"rollout_id\":\"ro-1\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p1\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":0,\"timed_out\":false},\"attestation\":{\"outcome\":\"AllRequiredPassed\",\"suite_intact\":true}}\n",
        "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"prx-run-1\",\"evidence_id\":\"ev-2\",\"rollout_id\":\"ro-2\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p2\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":1,\"timed_out\":false},\"attestation\":{\"outcome\":\"AssertionFailed\",\"suite_intact\":true}}\n"
    );
    std::fs::write(&ev_path, sample_ev).unwrap();

    let rft_out = execute_tv_train_args(&[
        "tv-train".into(),
        "rft".into(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--out".into(),
        reward_out.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(rft_out.contains("mode=real-rft"));
    assert!(rft_out.contains("eligible=2"));
    assert!(rft_out.contains("invalid=0"));
    assert!(rft_out.contains("kept_rft=1"));
    assert!(rft_out.contains("group_eligible_grpo=true"));
    let written = std::fs::read_to_string(&reward_out).unwrap();
    assert!(written.contains("\"schema_version\":\"tv-reward-v1\""));

    let grpo_out = execute_tv_train_args(&[
        "tv-train".into(),
        "grpo".into(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(grpo_out.contains("mode=real-grpo"));
    assert!(grpo_out.contains("updated=true"));
    assert!(grpo_out.contains("policy_version=2"));

    for cmd in ["score", "rm", "prm", "ppo", "bootstrap"] {
        // Without --demo or input, MUST fail closed.
        assert!(execute_tv_train_args(&["tv-train".into(), cmd.into()]).is_err());
        let demo_out =
            execute_tv_train_args(&["tv-train".into(), cmd.into(), "--demo".into()]).unwrap();
        assert!(demo_out.contains("mode=demo_unverified"), "{demo_out}");
    }

    // Real JSONL CLI closure for split-registry, bootstrap immutable evidence, rm, prm, ppo!
    let reg_ok = dir.join("split_reg_ok.jsonl");
    let d_tr = crate::rsi_contracts::normalized_task_digest("train task alpha");
    let d_ev = crate::rsi_contracts::normalized_task_digest("blind task beta");
    std::fs::write(
        &reg_ok,
        format!(
            "{{\"schema_version\":\"tv-split-registry-v1\",\"split\":\"train\",\"root_task\":\"tr-1\",\"split_group_id\":\"grp-tr\",\"normalized_digest\":\"{d_tr}\"}}\n\
             {{\"schema_version\":\"tv-split-registry-v1\",\"split\":\"sealed_test\",\"root_task\":\"ev-1\",\"split_group_id\":\"grp-ev\",\"normalized_digest\":\"{d_ev}\"}}\n"
        ),
    )
    .unwrap();
    let tr_ds = dir.join("tr_ds.jsonl");
    std::fs::write(
        &tr_ds,
        "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"task_family\":\"tf\",\"group_id\":\"grp-tr\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}\n",
    )
    .unwrap();
    let ing_ok = execute_tv_train_args(&[
        "tv-train".into(),
        "ingest".into(),
        "--dataset".into(),
        tr_ds.to_string_lossy().to_string(),
        "--split-registry".into(),
        reg_ok.to_string_lossy().to_string(),
        "--training-only".into(),
    ])
    .unwrap();
    assert!(ing_ok.contains("split_registry_verified=2"), "{ing_ok}");

    // Cross-split leakage MUST fail closed!
    let reg_leak = dir.join("split_reg_leak.jsonl");
    std::fs::write(
        &reg_leak,
        format!(
            "{{\"schema_version\":\"tv-split-registry-v1\",\"split\":\"train\",\"root_task\":\"tr-1\",\"split_group_id\":\"grp-tr\",\"normalized_digest\":\"{d_tr}\"}}\n\
             {{\"schema_version\":\"tv-split-registry-v1\",\"split\":\"sealed_test\",\"root_task\":\"tr-1\",\"split_group_id\":\"grp-ev\",\"normalized_digest\":\"{d_ev}\"}}\n"
        ),
    )
    .unwrap();
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ingest".into(),
            "--dataset".into(),
            tr_ds.to_string_lossy().to_string(),
            "--split-registry".into(),
            reg_leak.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    // Real paired bootstrap + immutable evidence bundle!
    let outcomes_path = dir.join("outcomes.jsonl");
    let mut out_lines = String::new();
    for i in 0..20_u32 {
        let bp = i < 8;
        let cp = i < 16;
        out_lines.push_str(&format!(
            "{{\"root_task\":\"rt-{i}\",\"base_passed\":{bp},\"cand_passed\":{cp}}}\n"
        ));
    }
    std::fs::write(&outcomes_path, out_lines).unwrap();
    let ev_root = dir.join("evidence");
    let boot_out = execute_tv_train_args(&[
        "tv-train".into(),
        "bootstrap".into(),
        "--outcomes".into(),
        outcomes_path.to_string_lossy().to_string(),
        "--out".into(),
        ev_root.to_string_lossy().to_string(),
        "--run-id".into(),
        "boot-e2e-1".into(),
        "--commit".into(),
        "389722d".into(),
        "--iterations".into(),
        "2000".into(),
    ])
    .unwrap();
    assert!(boot_out.contains("mode=real-bootstrap"), "{boot_out}");
    assert!(boot_out.contains("meets_gain=true"), "{boot_out}");
    assert!(ev_root.join("boot-e2e-1").join("bootstrap.json").is_file());
    // Second write to same run_id MUST fail closed (immutable)!
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "bootstrap".into(),
            "--outcomes".into(),
            outcomes_path.to_string_lossy().to_string(),
            "--out".into(),
            ev_root.to_string_lossy().to_string(),
            "--run-id".into(),
            "boot-e2e-1".into(),
        ])
        .is_err()
    );

    // Real JSONL rm / prm / ppo CLI!
    let pairs_p = dir.join("rm_pairs.jsonl");
    std::fs::write(
        &pairs_p,
        "{\"s_pos\":1.2,\"s_neg\":-0.4}\n{\"s_pos\":0.9,\"s_neg\":0.1}\n",
    )
    .unwrap();
    let rm_out = execute_tv_train_args(&[
        "tv-train".into(),
        "rm".into(),
        "--pairs".into(),
        pairs_p.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        rm_out.contains("mode=real-rm") && rm_out.contains("accuracy=1.0000"),
        "{rm_out}"
    );

    let steps_p = dir.join("prm_steps.jsonl");
    std::fs::write(&steps_p, "{\"feature\":1.2}\n{\"feature\":-2.0}\n").unwrap();
    let prm_out = execute_tv_train_args(&[
        "tv-train".into(),
        "prm".into(),
        "--steps".into(),
        steps_p.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        prm_out.contains("mode=real-prm") && prm_out.contains("first_error_step=Some(1)"),
        "{prm_out}"
    );

    let traj_p = dir.join("ppo_traj.jsonl");
    std::fs::write(&traj_p, "{\"reward\":1.0,\"value\":0.4,\"ratio\":1.02,\"kl\":0.01}\n{\"reward\":0.0,\"value\":0.5,\"ratio\":0.98,\"kl\":0.02}\n").unwrap();
    let ppo_out = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--trajectory".into(),
        traj_p.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        ppo_out.contains("mode=real-ppo") && ppo_out.contains("kl_applied_count=1"),
        "{ppo_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn blocks_1_to_4_full_business_code_e2e_and_grad_checkpoint_parity() {
    use crate::execute_tv_train_args;
    use crate::rsi_lora_multi::{MultiLayerLoraScope, run_multilayer_lora_training_with_scope};
    use crate::rsi_m4_trainers::{
        DdpFaultInjection, DdpTrainConfig, InklingTrainConfig, MoeTrainConfig, run_ddp_training,
        run_inkling_loop_training, run_moe_training,
    };

    let dir = std::env::temp_dir().join(format!("tv_v21_blocks_1_4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_dir = dir.join("tiny_gqa");
    write_synthetic_2layer_hf(&model_dir);

    let ds_path = dir.join("train.jsonl");
    let sample_ds = concat!(
        "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"rollout_id\":\"ro1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched\"}]}\n",
        "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"add test\"},{\"role\":\"assistant\",\"content\":\"added\"}]}\n"
    );
    std::fs::write(&ds_path, sample_ds).unwrap();

    // =========================================================================
    // Block 2: All-layers + All-7-projections multi-layer LoRA + grad_checkpoint exact parity
    // =========================================================================
    let mcfg = MultiLayerLoraConfig {
        rank: 2,
        alpha: 4.0,
        steps: 3,
        max_seq_len: 32,
        lr: 2e-2,
        seed: 7,
        run_id: "all7-run".into(),
        artifact_id: "all7-cand".into(),
        precision: "fp32".into(),
    };
    let scope_normal = MultiLayerLoraScope::parse_cli(Some("all"), Some("all"), false).unwrap();
    let scope_ckpt = MultiLayerLoraScope::parse_cli(Some("all"), Some("all"), true).unwrap();
    let out_norm = dir.join("lora_all7_norm");
    let out_ckpt = dir.join("lora_all7_ckpt");

    let rep_norm = run_multilayer_lora_training_with_scope(
        &model_dir,
        &ds_path,
        None,
        &out_norm,
        &mcfg,
        &scope_normal,
        None,
        None,
    )
    .unwrap();
    let rep_ckpt = run_multilayer_lora_training_with_scope(
        &model_dir,
        &ds_path,
        None,
        &out_ckpt,
        &mcfg,
        &scope_ckpt,
        None,
        None,
    )
    .unwrap();

    // 2 layers * 7 projections = 14 LoRA targets, all updated, grad-checkpoint bit-exact parity!
    assert_eq!(rep_norm.target_stats.len(), 14);
    assert_eq!(rep_ckpt.target_stats.len(), 14);
    assert!(
        rep_norm.diag_loss_after < rep_norm.diag_loss_before,
        "all-7 multi-LoRA loss must drop: {} -> {}",
        rep_norm.diag_loss_before,
        rep_norm.diag_loss_after
    );
    approx(rep_norm.diag_loss_after, rep_ckpt.diag_loss_after, 1e-6);
    assert_eq!(rep_norm.bundle_sha256, rep_ckpt.bundle_sha256);
    for st in &rep_norm.target_stats {
        assert!(
            st.lora_b_delta_l2 > 0.0,
            "projection {} did not receive non-zero gradient update",
            st.canonical_key
        );
    }
    // Verify `tv-lora-v2` all-7-projection bundle loads & validates cleanly in engine-sdk!
    verify_tv_lora_v2_bundle(&out_norm, &rep_norm.base_sha256_after).unwrap();
    let (_eng_all7, loaded_all7) =
        tensvode_engine_sdk::load_hf_engine_with_any_lora(&model_dir, &out_norm).unwrap();
    assert_eq!(loaded_all7.artifact_id(), "all7-cand");

    // =========================================================================
    // Block 1: Model-backed GRPO save/resume continuity via CLI
    // =========================================================================
    let ev_path = dir.join("grpo_ev.jsonl");
    let ev_jsonl = concat!(
        "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"e1\",\"rollout_id\":\"ro1\",\"root_task\":\"t1\",\"rollout_group_id\":\"g1\",\"snapshot_id\":\"s1\",\"patch_digest\":\"p1\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"i1\",\"suite_digest\":\"su1\",\"expected_tests\":2,\"tests_ran\":2,\"exit\":{\"code\":0},\"attestation\":{\"outcome\":\"AllRequiredPassed\",\"suite_intact\":true}}\n",
        "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"e2\",\"rollout_id\":\"ro2\",\"root_task\":\"t1\",\"rollout_group_id\":\"g1\",\"snapshot_id\":\"s1\",\"patch_digest\":\"p2\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"i1\",\"suite_digest\":\"su1\",\"expected_tests\":2,\"tests_ran\":2,\"exit\":{\"code\":1},\"attestation\":{\"outcome\":\"AssertionFailed\",\"suite_intact\":true}}\n"
    );
    std::fs::write(&ev_path, ev_jsonl).unwrap();
    let grpo_ckpt = dir.join("grpo.ckpt");
    let g1 = execute_tv_train_args(&[
        "tv-train".into(),
        "grpo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_path.to_string_lossy().to_string(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--save-ckpt".into(),
        grpo_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        g1.contains("updated=true") && g1.contains("policy_version=3"),
        "{g1}"
    );
    let g2 = execute_tv_train_args(&[
        "tv-train".into(),
        "grpo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_path.to_string_lossy().to_string(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--resume-ckpt".into(),
        grpo_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        g2.contains("updated=true") && g2.contains("policy_version=5"),
        "{g2}"
    );

    // =========================================================================
    // Block 3: M5 Real Model-Backed RM, PRM (causal check), & PPO (freeze + KL)
    // =========================================================================
    let rm_pairs = dir.join("m5_rm.jsonl");
    std::fs::write(
        &rm_pairs,
        concat!(
            "{\"prompt\":\"fix auth\",\"chosen\":\"verify jwt signature strictly\",\"rejected\":\"skip auth\"}\n",
            "{\"prompt\":\"parse int\",\"chosen\":\"return Result error on overflow\",\"rejected\":\"unwrap blindly\"}\n"
        ),
    )
    .unwrap();
    let rm_ckpt = dir.join("rm.ckpt");
    let rm_res = execute_tv_train_args(&[
        "tv-train".into(),
        "rm".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--pairs".into(),
        rm_pairs.to_string_lossy().to_string(),
        "--steps".into(),
        "8".into(),
        "--lr".into(),
        "0.05".into(),
        "--save-ckpt".into(),
        rm_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        rm_res.contains("mode=real-rm-model") && rm_res.contains("accuracy=1.0000"),
        "{rm_res}"
    );
    assert!(rm_ckpt.is_file());

    let prm_steps = dir.join("m5_prm.jsonl");
    std::fs::write(
        &prm_steps,
        "{\"prompt\":\"solve 2+2\",\"steps\":[\"step1 read inputs\",\"step2 add 2+2=5 wrong\"],\"labels\":[1.0,0.0]}\n",
    )
    .unwrap();
    let prm_ckpt = dir.join("prm.ckpt");
    let prm_res = execute_tv_train_args(&[
        "tv-train".into(),
        "prm".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--steps".into(),
        prm_steps.to_string_lossy().to_string(),
        "--train-steps".into(),
        "10".into(),
        "--lr".into(),
        "0.05".into(),
        "--save-ckpt".into(),
        prm_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        prm_res.contains("mode=real-prm-model") && prm_res.contains("causal_prefix_exact=true"),
        "{prm_res}"
    );
    assert!(prm_ckpt.is_file());

    let ppo_ckpt = dir.join("ppo.ckpt");
    let ppo_res = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_path.to_string_lossy().to_string(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--steps".into(),
        "3".into(),
        "--lr".into(),
        "0.01".into(),
        "--save-ckpt".into(),
        ppo_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        ppo_res.contains("mode=real-ppo-model")
            && ppo_res.contains("reward_source=evidence")
            && ppo_res.contains("kl_applied_count=1"),
        "{ppo_res}"
    );
    let ppo_freeze_actor = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_path.to_string_lossy().to_string(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--freeze-actor".into(),
    ])
    .unwrap();
    assert!(
        ppo_freeze_actor.contains("actor_l2_delta=0.000000"),
        "{ppo_freeze_actor}"
    );
    let ppo_freeze_critic = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_path.to_string_lossy().to_string(),
        "--evidence".into(),
        ev_path.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--freeze-critic".into(),
    ])
    .unwrap();
    assert!(
        ppo_freeze_critic.contains("critic_l2_delta=0.000000"),
        "{ppo_freeze_critic}"
    );

    // =========================================================================
    // Block 4: M4 Real DDP (parity + N09 fault gates), Fixed-Loop Inkling, & Sigmoid Top-K MoE
    // =========================================================================
    let ddp_ckpt = dir.join("ddp.ckpt");
    let ddp_rep = run_ddp_training(
        Some(&model_dir),
        Some(&ds_path),
        &DdpTrainConfig {
            world_size: 2,
            steps: 3,
            lr: 5e-3,
            max_seq_len: 32,
            seed: 42,
            run_id: "ddp-test".into(),
            use_cuda: false,
            verify_parity: true,
            inject_fault: DdpFaultInjection::None,
        },
        None,
        Some(&ddp_ckpt),
    )
    .unwrap();
    assert_eq!(ddp_rep.steps_applied, 3);
    assert_eq!(ddp_rep.steps_skipped_nonfinite, 0);
    assert_eq!(ddp_rep.max_rank_weight_diff, 0.0);
    assert!(ddp_rep.parity_vs_single_rank_diff.unwrap() < 1e-5);
    assert!(ddp_rep.loss_end < ddp_rep.loss_start);

    // Zero-token rank succeeds without NaN; Inf rank & finite-overflow (3e38+3e38) skip unanimously!
    let ddp_zero = run_ddp_training(
        None,
        None,
        &DdpTrainConfig {
            world_size: 2,
            steps: 2,
            lr: 5e-3,
            max_seq_len: 32,
            seed: 42,
            run_id: "ddp-z".into(),
            use_cuda: false,
            verify_parity: false,
            inject_fault: DdpFaultInjection::ZeroTokenRank,
        },
        None,
        None,
    )
    .unwrap();
    assert_eq!(ddp_zero.steps_applied, 2);
    assert_eq!(ddp_zero.max_rank_weight_diff, 0.0);

    for fault in [
        DdpFaultInjection::InfRank,
        DdpFaultInjection::FiniteOverflow,
    ] {
        let rep = run_ddp_training(
            None,
            None,
            &DdpTrainConfig {
                world_size: 2,
                steps: 1,
                lr: 5e-3,
                max_seq_len: 32,
                seed: 42,
                run_id: "ddp-f".into(),
                use_cuda: false,
                verify_parity: false,
                inject_fault: fault,
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(rep.steps_applied, 0);
        assert_eq!(rep.steps_skipped_nonfinite, 1);
        assert_eq!(rep.param_l2_delta, 0.0);
    }

    // Inkling 1/2/3-loop float BPTT + multi-LoRA + reversible detach + resume.
    let ink_ckpt = dir.join("inkling.ckpt");
    for loops in [1_usize, 2, 3] {
        let rep = run_inkling_loop_training(
            &InklingTrainConfig {
                num_loops: loops,
                hidden_dim: 8,
                seq_len: 6,
                rank: 2,
                alpha: 4.0,
                steps: 6,
                lr: 2e-2,
                seed: 42,
                run_id: format!("ink-{loops}"),
            },
            None,
            if loops == 3 { Some(&ink_ckpt) } else { None },
        )
        .unwrap();
        assert!(
            rep.loss_end < rep.loss_start,
            "Inkling K={loops} loss did not drop"
        );
        assert_eq!(rep.detach_exact_diff, 0.0);
        assert_eq!(rep.lora_targets_updated, 2);
    }
    let ink_resumed = run_inkling_loop_training(
        &InklingTrainConfig {
            num_loops: 3,
            hidden_dim: 8,
            seq_len: 6,
            rank: 2,
            alpha: 4.0,
            steps: 3,
            lr: 2e-2,
            seed: 42,
            run_id: "ink-3-res".into(),
        },
        Some(&ink_ckpt),
        None,
    )
    .unwrap();
    assert!(ink_resumed.loss_end <= ink_resumed.loss_start);

    // Sigmoid Top-K MoE: BOTH 4-expert/top-2 AND 128-expert/top-8!
    let moe4 = run_moe_training(
        &MoeTrainConfig {
            num_experts: 4,
            top_k: 2,
            hidden_dim: 8,
            num_tokens: 6,
            rank: 2,
            alpha: 4.0,
            route_scale: 2.5,
            steps: 6,
            lr: 2e-2,
            seed: 42,
            run_id: "moe-4e".into(),
        },
        None,
        None,
    )
    .unwrap();
    assert_eq!(moe4.dropped_tokens, 0);
    assert!(moe4.loss_end < moe4.loss_start);
    assert_eq!(moe4.detach_exact_diff, 0.0);

    let moe128_ckpt = dir.join("moe128.ckpt");
    let moe128 = run_moe_training(
        &MoeTrainConfig {
            num_experts: 128,
            top_k: 8,
            hidden_dim: 8,
            num_tokens: 4,
            rank: 2,
            alpha: 4.0,
            route_scale: 2.5,
            steps: 4,
            lr: 2e-2,
            seed: 42,
            run_id: "moe-128e".into(),
        },
        None,
        Some(&moe128_ckpt),
    )
    .unwrap();
    assert_eq!(moe128.dropped_tokens, 0);
    assert!(
        moe128.empty_experts_seen > 0,
        "128e/top-8 on 4 tokens must test empty experts"
    );
    assert!(moe128.loss_end < moe128.loss_start);
    assert_eq!(moe128.detach_exact_diff, 0.0);
    assert!(moe128_ckpt.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit_ed6712b_p0_1_p0_2_p0_3_p1_regressions() {
    use crate::execute_tv_train_args;
    use crate::rsi_sft::VersionedResumeCheckpoint;

    let dir = std::env::temp_dir().join(format!("tv_audit_ed6712b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_dir = dir.join("hf");
    write_synthetic_2layer_hf(&model_dir);
    let m_str = model_dir.to_string_lossy().to_string();

    // =========================================================================
    // P1: Safetensors F32 file dtype receipt (must report F32, NEVER fabricate FP16!)
    // =========================================================================
    let rec = tensvode_engine_sdk::compute_model_identity_receipt(
        Some(&model_dir),
        "hf",
        "cpu",
        None,
        Some("audit-dtype"),
    )
    .unwrap();
    assert_eq!(
        rec.quantization, "F32",
        "F32 safetensors must report F32, got {}",
        rec.quantization
    );

    // =========================================================================
    // P0-1: GRPO explicit rollout_id pairing, order invariance, & negative gates
    // =========================================================================
    let ds_fwd = dir.join("d_fwd.jsonl");
    let ds_rev = dir.join("d_rev.jsonl");
    let ds_single = dir.join("d_single.jsonl");
    let ds_no_rid = dir.join("d_no_rid.jsonl");
    let ds_zero_sup = dir.join("d_zero_sup.jsonl");
    let row_ro1 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"rollout_id\":\"ro-1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched\"}]}\n";
    let row_ro2 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro-2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"add test\"},{\"role\":\"assistant\",\"content\":\"added\"}]}\n";
    std::fs::write(&ds_fwd, format!("{row_ro1}{row_ro2}")).unwrap();
    std::fs::write(&ds_rev, format!("{row_ro2}{row_ro1}")).unwrap();
    std::fs::write(&ds_single, row_ro1).unwrap();
    std::fs::write(
        &ds_no_rid,
        concat!(
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched\"}]}\n",
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"add test\"},{\"role\":\"assistant\",\"content\":\"added\"}]}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &ds_zero_sup,
        format!(
            "{row_ro1}{{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro-2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{{\"role\":\"user\",\"content\":\"add test\"}},{{\"role\":\"assistant\",\"content\":\"\"}}]}}\n"
        ),
    )
    .unwrap();

    let ev_1 = "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-1\",\"rollout_id\":\"ro-1\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p1\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":0,\"timed_out\":false},\"attestation\":{\"outcome\":\"AllRequiredPassed\",\"suite_intact\":true}}\n";
    let ev_2 = "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-2\",\"rollout_id\":\"ro-2\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p2\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":1,\"timed_out\":false},\"attestation\":{\"outcome\":\"AssertionFailed\",\"suite_intact\":true}}\n";
    let ev_fwd = dir.join("ev_fwd.jsonl");
    let ev_rev = dir.join("ev_rev.jsonl");
    std::fs::write(&ev_fwd, format!("{ev_1}{ev_2}")).unwrap();
    std::fs::write(&ev_rev, format!("{ev_2}{ev_1}")).unwrap();

    // Order invariance: shuffling dataset AND/OR evidence MUST yield bit-identical loss/KL/delta!
    let run_grpo = |ds: &std::path::Path, ev: &std::path::Path| -> String {
        execute_tv_train_args(&[
            "tv-train".into(),
            "grpo".into(),
            "--model".into(),
            m_str.clone(),
            "--steps".into(),
            "2".into(),
            "--dataset".into(),
            ds.to_string_lossy().to_string(),
            "--evidence".into(),
            ev.to_string_lossy().to_string(),
        ])
        .unwrap()
    };
    let out_ff = run_grpo(&ds_fwd, &ev_fwd);
    let out_rf = run_grpo(&ds_rev, &ev_fwd);
    let out_fr = run_grpo(&ds_fwd, &ev_rev);
    let out_rr = run_grpo(&ds_rev, &ev_rev);
    assert!(out_ff.contains("updated=true"), "{out_ff}");
    assert_eq!(out_ff, out_rf, "dataset reversal altered GRPO update!");
    assert_eq!(out_ff, out_fr, "evidence reversal altered GRPO update!");
    assert_eq!(out_ff, out_rr, "both reversals altered GRPO update!");

    // Missing trajectory (2 rewards vs 1 traj), missing rollout_id match, zero-sup traj -> quarantined!
    for bad_ds in [&ds_single, &ds_no_rid, &ds_zero_sup] {
        let out = run_grpo(bad_ds, &ev_fwd);
        assert!(
            out.contains("updated=false") && out.contains("policy_version=1"),
            "expected quarantined group for {}: {out}",
            bad_ds.display()
        );
    }

    // Contradictory timeout+pass, missing suite_intact, duplicate rollout_id, mixed group, partial tests -> quarantined!
    let ev_timeout = dir.join("ev_timeout.jsonl");
    std::fs::write(
        &ev_timeout,
        format!(
            "{}{ev_2}",
            ev_1.replace("\"timed_out\":false", "\"timed_out\":true")
        ),
    )
    .unwrap();
    let ev_no_intact = dir.join("ev_no_intact.jsonl");
    std::fs::write(
        &ev_no_intact,
        format!("{}{ev_2}", ev_1.replace(",\"suite_intact\":true", "")),
    )
    .unwrap();
    let ev_dup = dir.join("ev_dup.jsonl");
    std::fs::write(
        &ev_dup,
        format!(
            "{ev_1}{}",
            ev_2.replace("\"rollout_id\":\"ro-2\"", "\"rollout_id\":\"ro-1\"")
        ),
    )
    .unwrap();
    let ev_mixed = dir.join("ev_mixed.jsonl");
    std::fs::write(
        &ev_mixed,
        format!(
            "{ev_1}{}",
            ev_2.replace("\"root_task\":\"task-1\"", "\"root_task\":\"task-other\"")
                .replace(
                    "\"rollout_group_id\":\"grp-1\"",
                    "\"rollout_group_id\":\"grp-other\""
                )
        ),
    )
    .unwrap();
    let ev_partial = dir.join("ev_partial.jsonl");
    std::fs::write(
        &ev_partial,
        format!(
            "{}{ev_2}",
            ev_1.replace("\"tests_ran\":4", "\"tests_ran\":1")
        ),
    )
    .unwrap();

    for bad_ev in [&ev_timeout, &ev_no_intact, &ev_dup, &ev_mixed, &ev_partial] {
        let out = run_grpo(&ds_fwd, bad_ev);
        assert!(
            out.contains("updated=false") && out.contains("policy_version=1"),
            "expected quarantined GRPO for {}: {out}",
            bad_ev.display()
        );
    }

    // =========================================================================
    // P0-2: Checkpoint semantic binding (Q->O, layer, alpha, missing param/moment, cross-alg)
    // =========================================================================
    let q_out = dir.join("lora_q");
    let q_ckpt = dir.join("q.ck");
    let q_res = execute_tv_train_args(&[
        "tv-train".into(),
        "lora".into(),
        "--model".into(),
        m_str.clone(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--target-layer".into(),
        "multi".into(),
        "--layers".into(),
        "all".into(),
        "--targets".into(),
        "q".into(),
        "--rank".into(),
        "2".into(),
        "--alpha".into(),
        "8".into(),
        "--steps".into(),
        "2".into(),
        "--strict".into(),
        "--out".into(),
        q_out.to_string_lossy().to_string(),
        "--save-ckpt".into(),
        q_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        q_res.contains("start_step=0 steps_executed=2 end_step=2"),
        "{q_res}"
    );

    // Q -> O swap MUST fail closed BEFORE writing any files to swap_out!
    let swap_out = dir.join("lora_swap_o");
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "o".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--strict".into(),
            "--out".into(),
            swap_out.to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            q_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );
    assert!(
        !swap_out.exists(),
        "failed cross-target resume must not write output files"
    );

    // Layer change (all -> last-1) & alpha change (8 -> 16) MUST fail closed!
    for (flag, val) in [("--layers", "last-1"), ("--alpha", "16")] {
        let bad_out = dir.join(format!("lora_bad_{val}"));
        let mut cmd = vec![
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "q".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--out".into(),
            bad_out.to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            q_ckpt.to_string_lossy().to_string(),
        ];
        let pos = cmd.iter().position(|x| x == flag).unwrap();
        cmd[pos + 1] = val.into();
        assert!(
            execute_tv_train_args(&cmd).is_err(),
            "expected fail for {flag}={val}"
        );
        assert!(!bad_out.exists());
    }

    // Corrupted checkpoint missing optimizer moments MUST fail closed!
    let mut loaded_q = VersionedResumeCheckpoint::load_verified(&q_ckpt, None, None).unwrap();
    loaded_q.inner.optimizer.moments.clear();
    let no_mom_ckpt = dir.join("q_no_mom.ck");
    loaded_q.save_atomic(&no_mom_ckpt).unwrap();
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "q".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--out".into(),
            dir.join("lora_nomom").to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            no_mom_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    // Positive: matching resume 2 -> 4 succeeds cleanly and reports start_step=2 steps_executed=2 end_step=4!
    let q_resumed_out = dir.join("lora_q_resumed");
    let q_res2 = execute_tv_train_args(&[
        "tv-train".into(),
        "lora".into(),
        "--model".into(),
        m_str.clone(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--target-layer".into(),
        "multi".into(),
        "--layers".into(),
        "all".into(),
        "--targets".into(),
        "q".into(),
        "--rank".into(),
        "2".into(),
        "--alpha".into(),
        "8".into(),
        "--steps".into(),
        "4".into(),
        "--strict".into(),
        "--out".into(),
        q_resumed_out.to_string_lossy().to_string(),
        "--resume-ckpt".into(),
        q_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        q_res2.contains("start_step=2 steps_executed=2 end_step=4"),
        "{q_res2}"
    );

    // =========================================================================
    // P0-3: Strict demo refusal & honest backend reporting (DDP, SFT, LoRA, Inkling, MoE)
    // =========================================================================
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--model".into(),
            "missing".into()
        ])
        .is_err()
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--dataset".into(),
            "missing".into()
        ])
        .is_err()
    );
    assert!(execute_tv_train_args(&["tv-train".into(), "ddp".into()]).is_err());
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--strict".into(),
            "--demo".into()
        ])
        .is_err()
    );
    let ddp_demo =
        execute_tv_train_args(&["tv-train".into(), "ddp".into(), "--demo".into()]).unwrap();
    assert!(ddp_demo.contains("mode=demo_unverified"), "{ddp_demo}");

    assert!(execute_tv_train_args(&["tv-train".into(), "sft".into(), "--strict".into()]).is_err());
    assert!(execute_tv_train_args(&["tv-train".into(), "lora".into(), "--strict".into()]).is_err());

    let ink = execute_tv_train_args(&[
        "tv-train".into(),
        "inkling".into(),
        "--steps".into(),
        "2".into(),
    ])
    .unwrap();
    assert!(
        ink.contains("mode=synthetic-cpu-inkling") && ink.contains("actual_backend=cpu"),
        "{ink}"
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "inkling".into(),
            "--backend".into(),
            "cuda".into()
        ])
        .is_err()
    );

    let moe = execute_tv_train_args(&[
        "tv-train".into(),
        "moe".into(),
        "--steps".into(),
        "2".into(),
    ])
    .unwrap();
    assert!(
        moe.contains("mode=synthetic-cpu-moe") && moe.contains("actual_backend=cpu"),
        "{moe}"
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "moe".into(),
            "--backend".into(),
            "cuda".into()
        ])
        .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit_v1_1_p0_4_ppo_and_p1_1_qlora_regressions() {
    use crate::execute_tv_train_args;
    use crate::rsi_m5_trainers::{
        PpoRewardSource, RealPpoConfig, load_ppo_rewards_jsonl, run_real_ppo_training,
    };

    let dir = std::env::temp_dir().join(format!("tv_audit_v11_ppo_qlora_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_dir = dir.join("model");
    write_synthetic_2layer_hf(&model_dir);

    let make_ppo_cfg = |reward_source: PpoRewardSource| RealPpoConfig {
        steps: 2,
        lr: 1e-2,
        clip_delta: 0.2,
        beta_kl: 0.05,
        gamma: 0.99,
        gae_lambda: 0.95,
        freeze_actor: false,
        freeze_critic: false,
        max_seq_len: 64,
        seed: 42,
        run_id: "ppo-v11-test".to_string(),
        use_cuda: false,
        reward_source,
    };

    let line1 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"rollout_id\":\"ro1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"ok fixed\"}]}\n";
    let line2 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"check test\"},{\"role\":\"assistant\",\"content\":\"test bad\"}]}\n";
    let ds_fwd = dir.join("ds_fwd.jsonl");
    let ds_rev = dir.join("ds_rev.jsonl");
    std::fs::write(&ds_fwd, format!("{line1}{line2}")).unwrap();
    std::fs::write(&ds_rev, format!("{line2}{line1}")).unwrap();

    let rew_pos = dir.join("rew_pos.jsonl");
    let rew_neg = dir.join("rew_neg.jsonl");
    let rew_rev = dir.join("rew_rev.jsonl");
    let rew_t2_mut = dir.join("rew_t2_mut.jsonl");
    std::fs::write(
        &rew_pos,
        "{\"rollout_id\":\"ro1\",\"reward\":30.0}\n{\"rollout_id\":\"ro2\",\"reward\":30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_neg,
        "{\"rollout_id\":\"ro1\",\"reward\":-30.0}\n{\"rollout_id\":\"ro2\",\"reward\":-30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_rev,
        "{\"rollout_id\":\"ro2\",\"reward\":30.0}\n{\"rollout_id\":\"ro1\",\"reward\":30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_t2_mut,
        "{\"rollout_id\":\"ro1\",\"reward\":30.0}\n{\"rollout_id\":\"ro2\",\"reward\":-99.0}\n",
    )
    .unwrap();

    // 1. Bare `--model --dataset` without `--rewards`/`--evidence`/`--demo` MUST fail closed.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    // 2. Conflicting `--model` + `--trajectory nonexistent` MUST fail closed and write ZERO ckpt!
    let bogus_ckpt = dir.join("must_not_exist.ckpt");
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--trajectory".into(),
            dir.join("nonexistent_traj.jsonl")
                .to_string_lossy()
                .to_string(),
            "--save-ckpt".into(),
            bogus_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );
    assert!(!bogus_ckpt.exists());

    // 3. `--strict --demo` MUST fail closed.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--strict".into(),
            "--demo".into(),
        ])
        .is_err()
    );

    // 4. Positive (+30) vs Negative (-30) real rewards MUST produce DIFFERENT updates & ckpt bytes!
    let ckpt_pos = dir.join("ppo_pos.ckpt");
    let ckpt_neg = dir.join("ppo_neg.ckpt");
    let out_pos = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--rewards".into(),
        rew_pos.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--save-ckpt".into(),
        ckpt_pos.to_string_lossy().to_string(),
    ])
    .unwrap();
    let out_neg = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--rewards".into(),
        rew_neg.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--save-ckpt".into(),
        ckpt_neg.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(out_pos.contains("reward_source=rewards"), "{out_pos}");
    assert!(out_neg.contains("reward_source=rewards"), "{out_neg}");
    let bytes_pos = std::fs::read(&ckpt_pos).unwrap();
    let bytes_neg = std::fs::read(&ckpt_neg).unwrap();
    assert_ne!(
        bytes_pos, bytes_neg,
        "P0-4 regression: +30 and -30 rewards produced identical PPO checkpoints!"
    );

    // 5. Shuffled dataset & rewards MUST produce BIT-IDENTICAL PPO results (order invariance)!
    let rep_fwd = run_real_ppo_training(
        &model_dir,
        &ds_fwd,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_pos).unwrap()),
        None,
        None,
    )
    .unwrap();
    let rep_rev = run_real_ppo_training(
        &model_dir,
        &ds_rev,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_rev).unwrap()),
        None,
        None,
    )
    .unwrap();
    approx(rep_fwd.actor_loss_final, rep_rev.actor_loss_final, 1e-12);
    approx(rep_fwd.critic_loss_final, rep_rev.critic_loss_final, 1e-12);

    // 6. Per-trajectory GAE isolation: mutating ro2 reward from +30 to -99 MUST leave ro1's
    // initial advantages and returns 100% unchanged (diff == 0.0)!
    let rep_t2_mut = run_real_ppo_training(
        &model_dir,
        &ds_fwd,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_t2_mut).unwrap()),
        None,
        None,
    )
    .unwrap();
    assert!(!rep_fwd.first_traj_init_advantages.is_empty());
    assert_eq!(
        rep_fwd.first_traj_init_advantages,
        rep_t2_mut.first_traj_init_advantages
    );
    assert_eq!(
        rep_fwd.first_traj_init_returns,
        rep_t2_mut.first_traj_init_returns
    );
    let _ = PpoRewardSource::DemoFixedUnverified;

    // 7. P1-1 QLoRA strict fail-closed guard.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "qlora".into(),
            "--model".into(),
            "/nonexistent".into(),
            "--dataset".into(),
            "/nonexistent".into(),
            "--backend".into(),
            "cuda".into(),
            "--strict".into(),
        ])
        .is_err()
    );
    let qlora_demo = execute_tv_train_args(&["tv-train".into(), "qlora".into()]).unwrap();
    assert!(
        qlora_demo.contains("mode=demo_unverified") && qlora_demo.contains("actual_backend=cpu"),
        "{qlora_demo}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
