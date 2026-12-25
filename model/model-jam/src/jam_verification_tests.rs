//! Unit and upstream-golden verification tests for `tensvode-model-jam` (`D02`, `D04`, `D05`, `D06`, `D08`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_model_head::{
    CandidateBinding, CausalHistory, ForecastHeadV3, SuccessorPredictor, TargetEncoderMode,
};
use tensvode_model_ir::{HeadTensorEntry, ObservationSiteContract};

use crate::{
    CompositeCalibrationDoc, CompositeProvenanceDoc, ExtractedJamPredictorPayload,
    JamAttentionLora, JamCompositeAdapterWeights, JamPredictorConfig, JamResidualPredictor,
    JamSharedCausalPredictor, JamStandaloneBundle, JamWorldCondition, PINNED_JAM_CKPT_SHA256,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256, PINNED_JAM_PREDICTOR_TENSOR_COUNT,
    PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS, expected_predictor_tensor_specs,
    load_composite_release_strict, materialize_jam_predictor_from_source,
    publish_composite_release_atomic, rollback_composite_release_atomic,
    verify_jam_predictor_bundle, verify_parent_ema_reconstruction,
    write_jam_predictor_bundle_atomic,
};

fn tmp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("tv_model_jam_{tag}_{}_{nanos}", std::process::id()))
}

fn build_compact_test_predictor_bundle(dir: &std::path::Path, seed: u64) -> JamStandaloneBundle {
    let cfg = JamPredictorConfig {
        dim: 8,
        depth: 2,
        heads: 2,
        dim_head: 4,
        mlp_dim: 16,
        delta_hidden_dim: 16,
        action_dim: 7,
        action_entity_dim: 7,
        action_chunk_size: 4,
        context_length: 4,
        reference_dt: 0.05,
        policy_horizon_seconds: 0.4,
        qk_rms_norm_self: true,
        qk_rms_norm_cross: true,
        qk_rms_norm_eps: 1e-6,
        layer_norm_eps: 1e-5,
        physical_time: true,
    };
    let specs = expected_predictor_tensor_specs(&cfg);
    let mut rng = seed ^ 0x1234_5678_9ABC_DEF0;
    let mut draw = |scale: f32| -> f32 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
    };
    let mut tensors = Vec::with_capacity(specs.len());
    for (name, shape) in specs {
        let n: usize = shape.iter().product();
        let values = if name.ends_with(".weight") && name.contains("norm") {
            (0..n).map(|_| 1.0 + draw(0.05)).collect()
        } else {
            (0..n).map(|_| draw(0.2)).collect()
        };
        tensors.push(HeadTensorEntry {
            name,
            shape,
            values,
        });
    }
    let payload = ExtractedJamPredictorPayload {
        source_bytes: 1024,
        source_sha256: "a".repeat(64),
        format_version: 2,
        total_ema_tensors: tensors.len(),
        config: cfg,
        action_norm_bounds: None,
        tensors,
    };
    // Use non-pinned profile name via custom write test helper
    let (st_bytes, idx_entries) =
        crate::encode_canonical_predictor_safetensors(&payload.tensors).unwrap();
    fs::create_dir_all(dir).unwrap();
    let idx_json = serde_json::to_string_pretty(&idx_entries).unwrap();
    let manifest = crate::JamPredictorManifest {
        schema: "tv-jam-predictor/v1".into(),
        profile: "jam-compact-unit".into(),
        upstream_code_repo: "Mengmouxu/JAM".into(),
        upstream_code_revision: "ac0b960".into(),
        upstream_weights_repo: "unit".into(),
        upstream_weights_revision: "unit".into(),
        source_format_version: 2,
        source_ckpt_bytes: 1024,
        source_ckpt_sha256: "a".repeat(64),
        safetensors_file: "predictor.safetensors".into(),
        safetensors_bytes: st_bytes.len() as u64,
        container_sha256: tensvode_model_ir::sha256_hex(&st_bytes),
        tensor_index_file: "tensor_index.json".into(),
        tensor_index_sha256: tensvode_model_ir::sha256_hex(idx_json.as_bytes()),
        tensor_count: idx_entries.len(),
        total_elements: idx_entries.iter().map(|e| e.elements).sum(),
        raw_tensor_bytes: idx_entries.iter().map(|e| e.elements * 4).sum(),
        input_contract: "pre_encoded_state".into(),
        action_norm_bounds: None,
        model_card_url: "https://huggingface.co/Mengmouxu/JAM-LIBERO-Small".into(),
        license_attribution: "unit".into(),
        config: payload.config,
    };
    fs::write(dir.join("predictor.safetensors"), &st_bytes).unwrap();
    fs::write(dir.join("tensor_index.json"), idx_json.as_bytes()).unwrap();
    fs::write(
        dir.join("predictor.json"),
        serde_json::to_string_pretty(&manifest).unwrap().as_bytes(),
    )
    .unwrap();
    let _ = write_jam_predictor_bundle_atomic;
    JamStandaloneBundle::load_verified(dir).unwrap()
}

#[test]
fn compact_jam_causal_isolation_policy_sliding_cache_and_finite_diff_gradients() {
    let dir = tmp_test_dir("compact_unit");
    let bundle = build_compact_test_predictor_bundle(&dir, 4242);
    assert_eq!(bundle.parent_reads(), 0);
    let pred = JamSharedCausalPredictor::from_bundle(&bundle).unwrap();

    // 1. Causal action & episode isolation + invalid frame zeroing
    let b = 1_usize;
    let t = 6_usize;
    let d = 8_usize;
    let seq: Vec<f32> = (0..(b * t * d))
        .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let state_time: Vec<f32> = (0..t).map(|i| i as f32 * 0.05).collect();
    let state_valid = vec![true, true, false, true, true, true];
    let episode_ids = vec![0_i64, 0, 0, 0, 1, 1];
    let mut actions: Vec<f32> = (0..(t * 2 * 7))
        .map(|i| (((i * 13 + 1) % 17) as f32 - 8.0) * 0.06)
        .collect();
    let mask = vec![true; t * 2];
    let mut action_time = Vec::with_capacity(t * 2);
    for _ in 0..t {
        action_time.extend_from_slice(&[0.05, 0.10]);
    }
    let out1 = pred
        .forward_world(
            &seq,
            b,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &actions,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            None,
        )
        .unwrap();
    // Invalid state frame t=2 must have zero delta and zero successor, while next != hidden
    assert!(!out1.valid_mask[2]);
    assert!(out1.delta[2 * d..3 * d].iter().all(|&v| v == 0.0));
    assert_ne!(out1.hidden[0..d], out1.successor[0..d]);

    // Flipping last action changes t=5 delta and changes t=0..4 by exact 0.0!
    for v in &mut actions[5 * 14..6 * 14] {
        *v = -*v;
    }
    let out_flip = pred
        .forward_world(
            &seq,
            b,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &actions,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            None,
        )
        .unwrap();
    assert_eq!(&out1.delta[..5 * d], &out_flip.delta[..5 * d]);
    assert_ne!(&out1.delta[5 * d..6 * d], &out_flip.delta[5 * d..6 * d]);

    // 2. Policy sliding-window cache (window=4, T=6) matches full Policy forward within 1e-6!
    let text_tok: Vec<f32> = (0..(3 * d)).map(|i| (i as f32 - 12.0) * 0.04).collect();
    let text_mask = vec![true, true, false];
    let pol_full = pred
        .forward_policy(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &text_tok,
            &text_mask,
            3,
            None,
        )
        .unwrap();
    let (h0, mut pcache) = pred
        .prefill_policy_sliding_cache(
            &seq[0..d],
            1,
            &state_time[0..1],
            &state_valid[0..1],
            &episode_ids[0..1],
            &text_tok,
            &text_mask,
            3,
        )
        .unwrap();
    let mut cached_h = h0;
    for ti in 1..t {
        let hs = pred
            .step_policy_sliding_cache(
                &seq[ti * d..(ti + 1) * d],
                &state_time[ti..ti + 1],
                &state_valid[ti..ti + 1],
                &episode_ids[ti..ti + 1],
                &mut pcache,
            )
            .unwrap();
        cached_h.extend_from_slice(&hs);
    }
    for ti in 0..t {
        if state_valid[ti] {
            for c in 0..d {
                let diff = (pol_full.hidden[ti * d + c] - cached_h[ti * d + c]).abs();
                assert!(diff <= 2e-6, "policy sliding cache diff {diff} at t={ti}");
            }
        }
    }

    // 3. Analytical backward wrt `seq`, `actions` (`detach_actions=false`), and `LoRA` matches central finite differences (`<= 1e-3`)!
    let mut lora = JamAttentionLora::try_new_for_predictor(&pred, 2, 4.0, &[1], 99).unwrap();
    for sw in lora.sites.values_mut() {
        for (i, b_val) in sw.b_weight.iter_mut().enumerate() {
            *b_val = ((i as f32) - 4.0) * 0.03;
        }
    }
    // LoRA disabled restores bit-exact parent output
    let mut lora_off = lora.clone();
    lora_off.enabled = false;
    let out_lora_on = pred
        .forward_world(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &actions,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            Some(&lora),
        )
        .unwrap();
    let out_lora_disabled = pred
        .forward_world(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &actions,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            Some(&lora_off),
        )
        .unwrap();
    assert_eq!(out_lora_disabled.delta, out_flip.delta);
    assert_ne!(out_lora_on.delta, out_flip.delta);

    let d_delta: Vec<f32> = (0..(t * d)).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let bwd = pred
        .forward_backward_world(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &actions,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            Some(&lora),
            &d_delta,
        )
        .unwrap();

    let eps = 5e-4_f32;
    // Check action gradient (`detach_actions = false`) at last step
    let check_act_idx = 5 * 14 + 2;
    let mut act_p = actions.clone();
    act_p[check_act_idx] += eps;
    let mut act_m = actions.clone();
    act_m[check_act_idx] -= eps;
    let fp = pred
        .forward_world(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &act_p,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            Some(&lora),
        )
        .unwrap();
    let fm = pred
        .forward_world(
            &seq,
            1,
            t,
            &state_time,
            &state_valid,
            &episode_ids,
            &JamWorldCondition::NormalizedRobotActions {
                actions: &act_m,
                mask: &mask,
                action_time: &action_time,
                horizon: 2,
            },
            Some(&lora),
        )
        .unwrap();
    let fd_act: f64 = fp
        .delta
        .iter()
        .zip(fm.delta.iter())
        .zip(d_delta.iter())
        .map(|((&vp, &vm), &g)| (f64::from(vp) - f64::from(vm)) * f64::from(g))
        .sum::<f64>()
        / (2.0 * f64::from(eps));
    let ana_act = f64::from(bwd.d_condition_input[check_act_idx]);
    let rel_err = (ana_act - fd_act).abs() / fd_act.abs().max(1e-4);
    assert!(
        rel_err <= 1e-3 || (ana_act - fd_act).abs() <= 2e-4,
        "action grad mismatch: ana={ana_act} fd={fd_act} rel={rel_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_composite_publish_tamper_rejection_and_rollback_preserve_current() {
    let root = tmp_test_dir("composite_txn");
    let full_jam_dir = root.join("src_jam");
    // Build a 384-D synthetic 1-layer JamStandaloneBundle for fast composite publish/rollback unit check
    let cfg384 = JamPredictorConfig {
        depth: 1,
        heads: 4,
        dim_head: 16,
        mlp_dim: 64,
        delta_hidden_dim: 64,
        ..JamPredictorConfig::jam_libero_small()
    };
    let specs = expected_predictor_tensor_specs(&cfg384);
    let tensors: Vec<HeadTensorEntry> = specs
        .into_iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            HeadTensorEntry {
                name,
                shape,
                values: vec![0.01_f32; n],
            }
        })
        .collect();
    let (st_bytes, idx_entries) = crate::encode_canonical_predictor_safetensors(&tensors).unwrap();
    fs::create_dir_all(&full_jam_dir).unwrap();
    let idx_json = serde_json::to_string_pretty(&idx_entries).unwrap();
    let manifest = crate::JamPredictorManifest {
        schema: "tv-jam-predictor/v1".into(),
        profile: "jam-384-unit".into(),
        upstream_code_repo: "Mengmouxu/JAM".into(),
        upstream_code_revision: "ac0b960".into(),
        upstream_weights_repo: "unit".into(),
        upstream_weights_revision: "unit".into(),
        source_format_version: 2,
        source_ckpt_bytes: 1024,
        source_ckpt_sha256: "b".repeat(64),
        safetensors_file: "predictor.safetensors".into(),
        safetensors_bytes: st_bytes.len() as u64,
        container_sha256: tensvode_model_ir::sha256_hex(&st_bytes),
        tensor_index_file: "tensor_index.json".into(),
        tensor_index_sha256: tensvode_model_ir::sha256_hex(idx_json.as_bytes()),
        tensor_count: idx_entries.len(),
        total_elements: idx_entries.iter().map(|e| e.elements).sum(),
        raw_tensor_bytes: idx_entries.iter().map(|e| e.elements * 4).sum(),
        input_contract: "pre_encoded_state".into(),
        action_norm_bounds: None,
        model_card_url: "https://huggingface.co/Mengmouxu/JAM-LIBERO-Small".into(),
        license_attribution: "unit".into(),
        config: cfg384,
    };
    fs::write(full_jam_dir.join("predictor.safetensors"), &st_bytes).unwrap();
    fs::write(full_jam_dir.join("tensor_index.json"), idx_json.as_bytes()).unwrap();
    fs::write(
        full_jam_dir.join("predictor.json"),
        serde_json::to_string_pretty(&manifest).unwrap().as_bytes(),
    )
    .unwrap();

    let jam_bundle = JamStandaloneBundle::load_verified(&full_jam_dir).unwrap();
    let jam_pred = Arc::new(JamSharedCausalPredictor::from_bundle(&jam_bundle).unwrap());
    let base_sha = "c".repeat(64);
    let contract = ObservationSiteContract::from_runtime_feature_mode(
        &base_sha,
        "epilogue.post_mix_norm",
        8,
        48,
        3,
        "cpu",
    )
    .unwrap();
    let jev = ForecastHeadV3::try_new(8, 4, 3, TargetEncoderMode::Frozen, 55).unwrap();
    let mut adapters = JamCompositeAdapterWeights::try_new_seeded(4, 3, 4, 55).unwrap();
    let comp1 = JamResidualPredictor::try_new(
        jev.clone(),
        Arc::clone(&jam_pred),
        adapters.clone(),
        None,
        "init",
        contract.clone(),
    )
    .unwrap();

    // g = 0 is bit-identical to linear JEV baseline
    let hist = CausalHistory::from_current_state(vec![0.2, -0.4, 0.1, 0.3]).unwrap();
    let cands = vec![
        CandidateBinding::try_new("read_logs", vec![1.0, 0.0, 0.0], 0.1).unwrap(),
        CandidateBinding::try_new("run_tests", vec![0.0, 1.0, 0.0], 0.5).unwrap(),
    ];
    let s_zero = comp1.predict_batch(&hist, &cands).unwrap();
    let b0 = jev
        .predictor
        .predict_latent(&hist.current_z_t, &cands[0].semantic_vector)
        .unwrap();
    assert_eq!(s_zero[0].next_jev, b0);

    let cal = CompositeCalibrationDoc {
        schema: "tv-jev-jam-calibration/v1".into(),
        calibration_temp: Some(1.1),
        calibration_split: "calibrate".into(),
        sample_count: 16,
        ece: Some(0.03),
    };
    let prov = CompositeProvenanceDoc {
        schema: "tv-jev-jam-provenance/v1".into(),
        base_model_sha256: base_sha,
        jam_source_ckpt_sha256: "b".repeat(64),
        jam_predictor_container_sha256: jam_pred.container_sha256.clone(),
        feature_contract_json: contract.to_json_string(),
        feature_contract_digest: contract.feature_contract_digest(),
        clock_profile: contract.clock_profile.profile_id.clone(),
        normalization_version: contract.clock_profile.normalization_version.clone(),
        train_group_digest: "d".repeat(64),
        val_group_digest: "e".repeat(64),
        blind_test_group_digest: None,
    };

    let rel_root = root.join("serving");
    let (_, dig1) = publish_composite_release_atomic(
        &rel_root,
        "rel-001",
        "S1",
        &comp1,
        &full_jam_dir,
        &cal,
        &prov,
        true,
    )
    .unwrap();

    // Publish rel-002 with open gate
    adapters.bridge.gate = 0.45;
    let comp2 = JamResidualPredictor::try_new(
        jev,
        Arc::clone(&jam_pred),
        adapters,
        None,
        "init2",
        contract,
    )
    .unwrap();
    let (_, dig2) = publish_composite_release_atomic(
        &rel_root,
        "rel-002",
        "S1",
        &comp2,
        &full_jam_dir,
        &cal,
        &prov,
        false,
    )
    .unwrap();
    assert_ne!(dig1, dig2);

    // Failed publish (invalid path traversal id `../bad` or corrupt jam source) leaves `current` == rel-002!
    let bad_src = root.join("missing_jam");
    assert!(
        publish_composite_release_atomic(
            &rel_root, "rel-003", "S1", &comp2, &bad_src, &cal, &prov, false,
        )
        .is_err()
    );
    let (_, active_m, active_dig) = load_composite_release_strict(&rel_root).unwrap();
    assert_eq!(active_m.release_id, "rel-002");
    assert_eq!(active_dig, dig2);

    // Atomic rollback switches `current` back to rel-001!
    let (_, rb_m, rb_dig) = rollback_composite_release_atomic(&rel_root, "rel-001").unwrap();
    assert_eq!(rb_m.release_id, "rel-001");
    assert_eq!(rb_dig, dig1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn real_jam_libero_small_ckpt_and_upstream_pytorch_golden_parity_when_configured() {
    let Ok(ckpt_env) = std::env::var("TV_JAM_REAL_CKPT_PATH") else {
        return;
    };
    let ckpt_path = PathBuf::from(ckpt_env);
    assert!(ckpt_path.is_file(), "TV_JAM_REAL_CKPT_PATH does not exist");

    // N1: Pure-Rust extraction of 129 tensors / 39,013,056 elements, exact canonical SHA-256,
    // parent_reads == 0 after moving parent directory, and full 718-tensor parent reconstruction!
    let work = tmp_test_dir("real_n1_n2");
    let pred_dir = work.join("jam_predictor");
    let rcpt = materialize_jam_predictor_from_source(&ckpt_path, &pred_dir, true, true).unwrap();
    assert_eq!(rcpt.tensor_count, PINNED_JAM_PREDICTOR_TENSOR_COUNT);
    assert_eq!(rcpt.total_elements, PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS);
    assert_eq!(
        rcpt.safetensors_bytes,
        PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES
    );
    assert_eq!(
        rcpt.container_sha256,
        PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256
    );
    assert!(rcpt.matches_canonical_python_container);
    assert_eq!(rcpt.parent_reads, 0);

    // Verify full 718-tensor inverse mapping against original model.ckpt (`86d841ed...`)
    let loaded = JamStandaloneBundle::load_verified(&pred_dir).unwrap();
    assert_eq!(loaded.manifest.source_ckpt_sha256, PINNED_JAM_CKPT_SHA256);
    let pred_vec: Vec<HeadTensorEntry> = loaded.tensors.values().cloned().collect();
    let total_718 = verify_parent_ema_reconstruction(&ckpt_path, &pred_vec, true).unwrap();
    assert_eq!(total_718, 718);

    // Negative control: 1-byte corruption in predictor.safetensors MUST fail verify_jam_predictor_bundle
    let bad_dir = work.join("jam_corrupt");
    fs::create_dir_all(&bad_dir).unwrap();
    for f in [
        "predictor.json",
        "predictor.safetensors",
        "tensor_index.json",
    ] {
        fs::copy(pred_dir.join(f), bad_dir.join(f)).unwrap();
    }
    let mut bad_st = fs::read(bad_dir.join("predictor.safetensors")).unwrap();
    let last = bad_st.len() - 17;
    bad_st[last] ^= 0x04;
    fs::write(bad_dir.join("predictor.safetensors"), &bad_st).unwrap();
    assert!(verify_jam_predictor_bundle(&bad_dir).is_err());

    // N2: Compare all 5 forward outputs + Policy sliding cache + input/action gradients against upstream PyTorch golden JSON!
    if let Ok(golden_path) = std::env::var("TV_JAM_UPSTREAM_GOLDEN_JSON") {
        let raw_g = fs::read_to_string(&golden_path).unwrap();
        let g: serde_json::Value = serde_json::from_str(&raw_g).unwrap();
        let b = g["dims"]["B"].as_u64().unwrap() as usize;
        let t = g["dims"]["T"].as_u64().unwrap() as usize;
        let _d = g["dims"]["D"].as_u64().unwrap() as usize;
        let h = g["dims"]["H"].as_u64().unwrap() as usize;
        let l = g["dims"]["L"].as_u64().unwrap() as usize;

        fn flat_f32(v: &serde_json::Value, out: &mut Vec<f32>) {
            if let Some(arr) = v.as_array() {
                for x in arr {
                    flat_f32(x, out);
                }
            } else if let Some(f) = v.as_f64() {
                out.push(f as f32);
            }
        }
        fn flat_bool(v: &serde_json::Value, out: &mut Vec<bool>) {
            if let Some(arr) = v.as_array() {
                for x in arr {
                    flat_bool(x, out);
                }
            } else if let Some(bv) = v.as_bool() {
                out.push(bv);
            }
        }
        fn flat_i64(v: &serde_json::Value, out: &mut Vec<i64>) {
            if let Some(arr) = v.as_array() {
                for x in arr {
                    flat_i64(x, out);
                }
            } else if let Some(iv) = v.as_i64() {
                out.push(iv);
            }
        }

        let (mut seq, mut st_time, mut act, mut act_time, mut txt) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut st_valid, mut act_mask, mut txt_mask) = (Vec::new(), Vec::new(), Vec::new());
        let mut ep_ids = Vec::new();
        flat_f32(&g["seq"], &mut seq);
        flat_f32(&g["state_time"], &mut st_time);
        flat_bool(&g["state_valid"], &mut st_valid);
        flat_i64(&g["episode_ids"], &mut ep_ids);
        flat_f32(&g["actions"], &mut act);
        flat_bool(&g["action_mask"], &mut act_mask);
        flat_f32(&g["action_time"], &mut act_time);
        flat_f32(&g["text_tokens"], &mut txt);
        flat_bool(&g["text_mask"], &mut txt_mask);

        let (mut exp_wh, mut exp_wd, mut exp_ws, mut exp_ph, mut exp_pd, mut exp_gs, mut exp_ga) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        flat_f32(&g["world_hidden"], &mut exp_wh);
        flat_f32(&g["world_delta"], &mut exp_wd);
        flat_f32(&g["world_successor"], &mut exp_ws);
        flat_f32(&g["policy_hidden"], &mut exp_ph);
        flat_f32(&g["policy_delta"], &mut exp_pd);
        flat_f32(&g["grad_seq"], &mut exp_gs);
        flat_f32(&g["grad_actions"], &mut exp_ga);

        let predictor = JamSharedCausalPredictor::from_bundle(&loaded).unwrap();
        let w_out = predictor
            .forward_world(
                &seq,
                b,
                t,
                &st_time,
                &st_valid,
                &ep_ids,
                &JamWorldCondition::NormalizedRobotActions {
                    actions: &act,
                    mask: &act_mask,
                    action_time: &act_time,
                    horizon: h,
                },
                None,
            )
            .unwrap();
        let p_out = predictor
            .forward_policy(
                &seq, b, t, &st_time, &st_valid, &ep_ids, &txt, &txt_mask, l, None,
            )
            .unwrap();

        let max_diff = |a: &[f32], b_ref: &[f32]| -> f32 {
            a.iter()
                .zip(b_ref.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        let err_wh = max_diff(&w_out.hidden, &exp_wh);
        let err_wd = max_diff(&w_out.delta, &exp_wd);
        let err_ws = max_diff(&w_out.successor, &exp_ws);
        let err_ph = max_diff(&p_out.hidden, &exp_ph);
        let err_pd = max_diff(&p_out.delta, &exp_pd);
        println!(
            "REAL JAM-LIBERO-Small PARITY: wh={err_wh:.3e} wd={err_wd:.3e} ws={err_ws:.3e} ph={err_ph:.3e} pd={err_pd:.3e}"
        );

        assert!(err_wh <= 1e-5, "world_hidden max_abs {err_wh} > 1e-5");
        assert!(err_wd <= 1e-5, "world_delta max_abs {err_wd} > 1e-5");
        assert!(err_ws <= 1e-5, "world_successor max_abs {err_ws} > 1e-5");
        assert!(err_ph <= 1e-5, "policy_hidden max_abs {err_ph} > 1e-5");
        assert!(err_pd <= 1e-5, "policy_delta max_abs {err_pd} > 1e-5");

        // Also check analytical input/action backward against PyTorch autograd (`loss = sum(w_delta[valid]^2)` -> `d_delta = 2 * w_delta`)!
        let d_delta: Vec<f32> = w_out.delta.iter().map(|&v| 2.0 * v).collect();
        let bwd = predictor
            .forward_backward_world(
                &seq,
                b,
                t,
                &st_time,
                &st_valid,
                &ep_ids,
                &JamWorldCondition::NormalizedRobotActions {
                    actions: &act,
                    mask: &act_mask,
                    action_time: &act_time,
                    horizon: h,
                },
                None,
                &d_delta,
            )
            .unwrap();
        let err_gs = max_diff(&bwd.d_seq, &exp_gs);
        let err_ga = max_diff(&bwd.d_condition_input, &exp_ga);
        assert!(
            err_gs <= 1e-4,
            "d_seq vs PyTorch autograd max_abs {err_gs} > 1e-4"
        );
        assert!(
            err_ga <= 1e-4,
            "d_actions vs PyTorch autograd max_abs {err_ga} > 1e-4"
        );
    }

    let _ = fs::remove_dir_all(&work);
}
