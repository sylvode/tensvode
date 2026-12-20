//! Compiled Rust inference/core/model/decode/runtime/bench kernel vector emitter
//! covering canonical directions `D01, D02, D03, D04_scalar, D07, D08, D10, D11, D13, D17, D21, D22, D23`.
//!
//! Every single emitted vector calls the exact production Rust symbol listed in
//! `spec/math/D01..D24-binding.json` (zero inline hand-coded substitutes).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use tensvode_bench_core::trial::TuningMode;
use tensvode_bench_correctness::decode_gate::{
    DECODE_ROUND_PROBE_SCHEMA_V2, DecodeProbeIdentity, DecodeRoundProbe, DecodeVerificationScope,
    NumericToleranceBudget, verify_decode_round_probe,
};
use tensvode_bench_correctness::{holm_bonferroni_stepdown, two_sided_binomial_z_pvalues};
use tensvode_bench_runtime::compute_end_to_end_speculative_speedup;
use tensvode_core_dtype::{
    f16_to_f32, f32_to_f16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, ue8m0_to_f32,
};
use tensvode_core_error::CoreResult;
use tensvode_core_shape::{DenseViewSpec, Shape, Strides};
use tensvode_core_types::{ByteSize, IsolationDomainId, SeqId, TokenId};
use tensvode_cpu_matmul::tiled_matmul_f32;
use tensvode_cpu_scalar::{matmul_f32, stable_softmax_f64};
use tensvode_cpu_threadpool::CpuWorkerPool;
use tensvode_decode_core::SamplingParams;
use tensvode_decode_logits::{SamplingPolicyV1, compute_filtered_distribution_with_policy_f64};
use tensvode_decode_verify::verify_speculative_chain_with_draws;
use tensvode_kv_arena::KvPageArena;
use tensvode_model_ir::graph_verify::{
    SpliceExecutionManifest, SpliceTransformMode, verify_splice_execution_manifest,
};
use tensvode_model_recurrent::{
    GatedDeltaNetConfig, GatedDeltaNetLayer, GatedDeltaNetState, diagnose_linear_step_gain,
};
use tensvode_model_rope::{
    RopeScalingConfig, apply_partial_rope_with_positions, build_rope_inv_freqs,
    rope_config_digest_64,
};
use tensvode_runtime_scheduler::{ActiveContinuousSeq, AdmissionConfig, ContinuousScheduler};

/// Emits compiled Rust production outputs for canonical inference-plane directions
/// `D01, D02, D03, D04_scalar, D07, D08, D10, D11, D13, D17, D21, D22, D23`.
pub(crate) fn emit_infer_plane_vectors() -> CoreResult<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();

    // ------------------------------------------------------------------
    // D01: shape.dense_view.validate
    // ------------------------------------------------------------------
    let d01_valid = DenseViewSpec::validate(
        Shape::new(&[2, 3, 4])?,
        Strides::new(&[12, 4, 1])?,
        0,
        4,
        4,
        2 * 3 * 4 * 4,
        true,
    )?;
    let d01_overlap_rejected = DenseViewSpec::validate(
        Shape::new(&[2, 3, 4])?,
        Strides::new(&[4, 4, 1])?,
        0,
        4,
        4,
        2 * 3 * 4 * 4,
        true,
    )
    .is_err();
    let d01_oob_rejected = DenseViewSpec::validate(
        Shape::new(&[2, 3, 4])?,
        Strides::new(&[12, 4, 1])?,
        0,
        4,
        4,
        2 * 3 * 4 * 4 - 1,
        false,
    )
    .is_err();
    out.insert(
        "D01".to_string(),
        json!({
            "op": "shape.dense_view.validate",
            "symbol": "core/core-shape/src/lib.rs::DenseViewSpec::validate",
            "valid_reachable_range": [d01_valid.reachable_byte_range.0, d01_valid.reachable_byte_range.1],
            "valid_writable_non_overlapping": d01_valid.writable_non_overlapping,
            "overlap_rejected": d01_overlap_rejected,
            "oob_rejected": d01_oob_rejected,
        }),
    );

    // ------------------------------------------------------------------
    // D02: dtype.float_cast (IEEE-754 FP16 / FP8 E4M3 / FP4 E2M1 / UE8M0)
    // ------------------------------------------------------------------
    let f16_inputs: [f32; 11] = [
        0.0,
        -0.0,
        1.0,
        1.0 + (1.0 / 2048.0),
        1.0 + (3.0 / 2048.0),
        -3.5,
        65_504.0,
        70_000.0,
        5.960_464_5e-8,
        2.980_232_2e-8,
        0.000_061_035_156,
    ];
    let f16_cases: Vec<Value> = f16_inputs
        .iter()
        .map(|&v| {
            let bits = f32_to_f16(v);
            json!({
                "input_f32": v,
                "input_f32_bits": format!("0x{:08x}", v.to_bits()),
                "f16_bits": bits,
                "roundtrip_f32": f16_to_f32(bits),
            })
        })
        .collect();
    let fp8_vals = [0.0_f32, 1.0, 1.5, -2.25, 448.0, 500.0];
    let fp8_cases: Vec<Value> = fp8_vals
        .iter()
        .map(|&v| {
            let bits = f32_to_fp8_e4m3_rne(v, true);
            json!({ "input": v, "bits": bits, "roundtrip": fp8_e4m3_to_f32(bits) })
        })
        .collect();
    let fp4_vals = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -6.0, 9.0];
    let fp4_cases: Vec<Value> = fp4_vals
        .iter()
        .map(|&v| {
            let bits = f32_to_fp4_e2m1_rne(v).unwrap_or(0);
            json!({ "input": v, "bits": bits, "roundtrip": fp4_e2m1_to_f32(bits) })
        })
        .collect();
    let ue8m0_cases: Vec<Value> = [0_u8, 126, 127, 128, 130]
        .iter()
        .map(|&e| json!({ "exp_bits": e, "value": ue8m0_to_f32(e) }))
        .collect();
    out.insert(
        "D02".to_string(),
        json!({
            "op": "dtype.float_cast",
            "symbol": "core/core-dtype/src/lib.rs::{f32_to_f16,f32_to_fp8_e4m3_rne,f32_to_fp4_e2m1_rne,ue8m0_to_f32}",
            "f16_cases": f16_cases,
            "fp8_cases": fp8_cases,
            "fp4_cases": fp4_cases,
            "ue8m0_cases": ue8m0_cases,
        }),
    );

    // ------------------------------------------------------------------
    // D03: linalg.matmul_tiled (tiled_matmul_f32 vs matmul_f32)
    // ------------------------------------------------------------------
    let (m, k, n) = (3_usize, 5_usize, 4_usize);
    let mat_a: Vec<f32> = (0..(m * k)).map(|i| ((i as f32) - 7.0) * 0.25).collect();
    let mat_b: Vec<f32> = (0..(k * n)).map(|i| ((i as f32) - 9.0) * 0.5).collect();
    let pool = CpuWorkerPool::new(2);
    let c_tiled = tiled_matmul_f32(&mat_a, &mat_b, m, k, n, &pool)?;
    let c_scalar = matmul_f32(&mat_a, &mat_b, m, k, n)?;
    out.insert(
        "D03".to_string(),
        json!({
            "op": "linalg.matmul_tiled",
            "symbol": "cpu/cpu-matmul/src/lib.rs::tiled_matmul_f32",
            "m": m,
            "k": k,
            "n": n,
            "a": mat_a,
            "b": mat_b,
            "c_tiled": c_tiled,
            "c_scalar": c_scalar,
        }),
    );

    // ------------------------------------------------------------------
    // D04 (cpu-scalar part): stable_softmax_f64 at extreme 2^53 offsets
    // ------------------------------------------------------------------
    let shift_53 = (1_u64 << 53) as f64;
    let d04_logits = vec![shift_53, shift_53 + 2.0, shift_53 - 4.0];
    let d04_probs = stable_softmax_f64(&d04_logits)?;
    let d04_nan_rejected = stable_softmax_f64(&[1.0, f64::NAN]).is_err();
    out.insert(
        "D04_scalar".to_string(),
        json!({
            "op": "info.log_softmax_kl_ce",
            "symbol": "cpu/cpu-scalar/src/lib.rs::stable_softmax_f64",
            "logits": d04_logits,
            "probs": d04_probs,
            "nan_rejected": d04_nan_rejected,
        }),
    );

    // ------------------------------------------------------------------
    // D07: decode.speculative_verify (acceptance coupling + p=0 u=0 reject)
    // ------------------------------------------------------------------
    let draft_toks = vec![TokenId(0), TokenId(1)];
    let q_probs = vec![vec![0.5, 0.5, 0.0], vec![0.2, 0.8, 0.0]];
    let p_probs = vec![
        vec![0.25, 0.75, 0.0],
        vec![0.1, 0.4, 0.5],
        vec![0.2, 0.3, 0.5],
    ];
    let v_res =
        verify_speculative_chain_with_draws(&draft_toks, &q_probs, &p_probs, &[0.4, 0.9], 0.5)?;
    let v_p0_u0 = verify_speculative_chain_with_draws(
        &[TokenId(2)],
        &[vec![0.5, 0.0, 0.5]],
        &[vec![0.6, 0.4, 0.0], vec![1.0, 0.0, 0.0]],
        &[0.0],
        0.1,
    )?;
    out.insert(
        "D07".to_string(),
        json!({
            "op": "decode.speculative_verify",
            "symbol": "decode/decode-verify/src/lib.rs::verify_speculative_chain_with_draws",
            "accepted_count": v_res.accepted_count,
            "final_token": v_res.final_token.0,
            "p0_u0_accepted_count": v_p0_u0.accepted_count,
            "p0_u0_final_token": v_p0_u0.final_token.0,
        }),
    );

    // ------------------------------------------------------------------
    // D08: decode.sample_filtered_distribution
    // ------------------------------------------------------------------
    let d08_logits = vec![2.0_f32, 1.0, 0.5, -1.0, 2.0];
    let d08_hist = vec![TokenId(0)];
    let d08_params = SamplingParams {
        temperature: 0.8,
        top_k: Some(3),
        top_p: Some(0.9),
        min_p: None,
        repetition_penalty: 1.25,
        seed: 42,
        json_schema: None,
    };
    let d08_res = compute_filtered_distribution_with_policy_f64(
        &d08_logits,
        &d08_hist,
        None,
        &d08_params,
        &SamplingPolicyV1::legacy_compat(),
    )?;
    out.insert(
        "D08".to_string(),
        json!({
            "op": "decode.sample_filtered_distribution",
            "symbol": "decode/decode-logits/src/lib.rs::compute_filtered_distribution_with_policy_f64",
            "raw_logits": d08_logits,
            "history": [0_u32],
            "temperature": d08_params.temperature,
            "top_k": d08_params.top_k,
            "top_p": d08_params.top_p,
            "repetition_penalty": d08_params.repetition_penalty,
            "active_candidates": d08_res.active_candidates,
            "probs": d08_res.probs,
        }),
    );

    // ------------------------------------------------------------------
    // D10: rope.apply_rotary_embedding (config digest + 1M context pos=1_048_575)
    // ------------------------------------------------------------------
    let scaling = RopeScalingConfig::Standard;
    let rope_digest = rope_config_digest_64(8, 10_000.0, &scaling, 0.5, true);
    let (inv_freqs, mscale) = build_rope_inv_freqs(8, 10_000.0, &scaling)?;
    let rope_x = vec![1.0_f32, -0.5, 0.75, 0.25, -1.25, 0.5, 0.125, -0.875];
    let rope_pos17 = apply_partial_rope_with_positions(&rope_x, &[17], 1, 8, 10_000.0, 0.5, true)?;
    let rope_pos1m =
        apply_partial_rope_with_positions(&rope_x, &[1_048_575], 1, 8, 10_000.0, 0.5, true)?;
    out.insert(
        "D10".to_string(),
        json!({
            "op": "rope.apply_rotary_embedding",
            "symbol": "model/model-rope/src/lib.rs::apply_partial_rope_with_positions",
            "config_digest_hex": format!("{rope_digest:016x}"),
            "inv_freqs": inv_freqs,
            "mscale": mscale,
            "input": rope_x,
            "pos_17": rope_pos17,
            "pos_1m": rope_pos1m,
            "rotary_dim": 4,
            "theta": 10_000.0,
        }),
    );

    // ------------------------------------------------------------------
    // D11: recurrent.gated_deltanet_step (atomic commit + non-normal gain diag)
    // ------------------------------------------------------------------
    let gdn_cfg = GatedDeltaNetConfig {
        hidden_dim: 4,
        num_key_heads: 1,
        num_value_heads: 1,
        key_head_dim: 2,
        value_head_dim: 2,
        conv_kernel_dim: 2,
    };
    let conv_dim = gdn_cfg.conv_dim();
    let v_dim = gdn_cfg.v_dim();
    let gdn_layer = GatedDeltaNetLayer {
        config: gdn_cfg.clone(),
        qkv_proj_weight: (0..(4 * conv_dim))
            .map(|i| ((i as f32) * 0.21).sin() * 0.2)
            .collect(),
        gate_proj_weight: vec![0.1_f32; 4 * v_dim],
        alpha_proj_weight: vec![0.25_f32; 4],
        beta_proj_weight: vec![0.15_f32; 4],
        conv_weight: vec![0.3_f32; conv_dim * 2],
        conv_bias: vec![0.0_f32; conv_dim],
        out_proj_weight: vec![0.2_f32; v_dim * 4],
    };
    let mut gdn_state = GatedDeltaNetState::zeros(&gdn_cfg)?;
    let gdn_out = gdn_layer.forward_step(&[0.5, -0.25, 0.75, -0.5], &mut gdn_state)?;
    let state_before_nan = gdn_state.clone();
    let gdn_nan_rejected = gdn_layer
        .forward_step(&[f32::NAN, 0.0, 0.0, 0.0], &mut gdn_state)
        .is_err();
    let gdn_rollback_exact = gdn_state == state_before_nan;
    let gain_diag = diagnose_linear_step_gain(&[0.9_f64, 10.0, 0.0, 0.9], 2, &[1, 2, 4, 8], 16)?;
    out.insert(
        "D11".to_string(),
        json!({
            "op": "recurrent.gated_deltanet_step",
            "symbol": "model/model-recurrent/src/lib.rs::GatedDeltaNetLayer::forward_step",
            "step_out": gdn_out,
            "nan_rejected": gdn_nan_rejected,
            "rollback_exact": gdn_rollback_exact,
            "max_observed_gain": gain_diag.max_observed_gain,
            "transient_amplification_detected": gain_diag.transient_amplification_detected,
        }),
    );

    // ------------------------------------------------------------------
    // D13: kv.arena_page_transaction (generation token, CoW fork, zeroize)
    // ------------------------------------------------------------------
    let mut arena = KvPageArena::new(4, 2, 2);
    let dom = IsolationDomainId::authorized_public();
    let priv_dom = IsolationDomainId::try_private(7).unwrap_or(dom);
    let h1 = arena.allocate_zeroed_handle(dom)?;
    {
        let p = arena.get_mut_checked(h1)?;
        p.k_data = vec![1.25, -2.5, 3.75, 0.5];
        p.v_data = vec![0.5, 1.0, -0.5, 2.0];
        p.valid_tokens = 2;
    }
    let h_cow = arena.cow_fork_to_private_checked(h1, 2, priv_dom)?;
    let cow_copy_matches = arena.get_checked(h_cow)?.k_data == vec![1.25, -2.5, 3.75, 0.5];
    let active_lease_free_rejected = arena.free_and_zeroize_checked(h1).is_err();
    let _ = arena.release_lease_checked(h1)?;
    arena.free_and_zeroize_checked(h1)?;
    let stale_handle_rejected = arena.get_checked(h1).is_err();
    let h_reused = arena.allocate_zeroed_handle(dom)?;
    let reused_is_zeroized = arena
        .get_checked(h_reused)?
        .k_data
        .iter()
        .all(|&v| v == 0.0);
    out.insert(
        "D13".to_string(),
        json!({
            "op": "kv.arena_page_transaction",
            "symbol": "kv-cache/kv-arena/src/lib.rs::KvPageArena::allocate_zeroed_handle",
            "cow_copy_matches": cow_copy_matches,
            "active_lease_free_rejected": active_lease_free_rejected,
            "stale_handle_rejected": stale_handle_rejected,
            "reused_generation_gt_old": h_reused.generation > h1.generation,
            "reused_is_zeroized": reused_is_zeroized,
        }),
    );

    // ------------------------------------------------------------------
    // D17: model_ir.splice_manifest_verify
    // ------------------------------------------------------------------
    let mut allowed = BTreeSet::new();
    allowed.insert("layer_17".to_string());
    let mut ports = BTreeMap::new();
    ports.insert("layer_17.in".to_string(), "row_major_h2304".to_string());
    let mut scales = BTreeMap::new();
    scales.insert("layer_17.moe".to_string(), "sha256_scale_v1".to_string());
    let valid_manifest = SpliceExecutionManifest {
        transform_id: "tx_writeback_v1".to_string(),
        source_graph_digest: "src_sha_001".to_string(),
        target_graph_digest: "tgt_sha_002".to_string(),
        mode: SpliceTransformMode::StrictHomologousReinsertion,
        applied_transform_ids: BTreeSet::new(),
        allowed_mutated_nodes: allowed.clone(),
        observed_mutated_nodes: allowed,
        expected_port_orientations: ports.clone(),
        observed_port_orientations: ports,
        expected_quant_scale_digests: scales.clone(),
        observed_quant_scale_digests: scales,
        required_kv_generation: 3,
        observed_kv_generation: 3,
        rollback_source_digest: "src_sha_001".to_string(),
        approx_error_budget: None,
    };
    let d17_ok = verify_splice_execution_manifest(&valid_manifest)?;
    let mut dup_manifest = valid_manifest.clone();
    dup_manifest
        .applied_transform_ids
        .insert("tx_writeback_v1".to_string());
    let d17_dup_rejected = verify_splice_execution_manifest(&dup_manifest).is_err();
    let mut bad_kv_manifest = valid_manifest;
    bad_kv_manifest.observed_kv_generation = 2;
    let d17_kv_mismatch_rejected = verify_splice_execution_manifest(&bad_kv_manifest).is_err();
    out.insert(
        "D17".to_string(),
        json!({
            "op": "model_ir.splice_manifest_verify",
            "symbol": "model/model-ir/src/graph_verify.rs::verify_splice_execution_manifest",
            "kv_generation_verified": d17_ok.kv_generation_verified,
            "affected_node_count": d17_ok.affected_nodes.len(),
            "dup_transform_rejected": d17_dup_rejected,
            "kv_mismatch_rejected": d17_kv_mismatch_rejected,
        }),
    );

    // ------------------------------------------------------------------
    // D21: runtime.continuous_scheduler_step
    // ------------------------------------------------------------------
    let mut sched =
        ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(64 * 1024 * 1024));
    sched.enroll_active_sequence(ActiveContinuousSeq {
        seq_id: SeqId(10),
        priority: 1,
        prompt_tokens: (0..12).map(TokenId).collect(),
        materialized_pos: 0,
        frontier_token: TokenId(11),
        remaining_decode_budget: 4,
    });
    sched.enroll_active_sequence(ActiveContinuousSeq {
        seq_id: SeqId(20),
        priority: 1,
        prompt_tokens: vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
        materialized_pos: 3,
        frontier_token: TokenId(4),
        remaining_decode_budget: 4,
    });
    let step_batch = sched.build_mixed_continuous_step(6, 4, 1_048_576)?;
    let (seq_cnt, total_toks) = step_batch
        .as_ref()
        .map(|b| (b.seq_ids.len(), b.flat_tokens.len()))
        .unwrap_or((0, 0));
    out.insert(
        "D21".to_string(),
        json!({
            "op": "runtime.continuous_scheduler_step",
            "symbol": "runtime/runtime-scheduler/src/lib.rs::ContinuousScheduler::build_mixed_continuous_step",
            "batch_emitted": step_batch.is_some(),
            "scheduled_seq_count": seq_cnt,
            "total_step_tokens": total_toks,
            "step_token_budget": 6,
            "event_log_len": sched.event_log().len(),
        }),
    );

    // ------------------------------------------------------------------
    // D22: bench.service_regression_and_holm
    // ------------------------------------------------------------------
    let counts = [2126_usize, 3832, 6042, 8000];
    let expected_probs = [0.10_f64, 0.20, 0.30, 0.40];
    let raw_p = two_sided_binomial_z_pvalues(&counts, &expected_probs)?;
    let holm_res = holm_bonferroni_stepdown(&raw_p, 0.05)?;
    let spec_speedup = compute_end_to_end_speculative_speedup(2500, 1000);
    out.insert(
        "D22".to_string(),
        json!({
            "op": "bench.service_regression_and_holm",
            "symbol": "benchmark/bench-correctness/src/lib.rs::holm_bonferroni_stepdown",
            "counts": counts,
            "expected_probs": expected_probs,
            "raw_pvalues": raw_p,
            "holm_rejected_indices": holm_res.rejected_indices,
            "holm_null_retained": holm_res.null_retained,
            "spec_speedup": spec_speedup,
        }),
    );

    // ------------------------------------------------------------------
    // D23: bench.decode_round_probe_gate
    // ------------------------------------------------------------------
    let make_probe =
        |step_idx: usize, logits: Vec<f32>, routes: Vec<(usize, f32)>| DecodeRoundProbe {
            scope: DecodeVerificationScope::FixedInputTrace,
            step_idx,
            sampled_token_id: 2,
            from_retokenized_text: false,
            logits,
            top_k_routes: routes,
            expected_top_k: 2,
            scale_digest: "scale_sha_v1".to_string(),
            new_kv_rows: vec![0.25, -0.5, 0.75, 1.0],
            identity: Some(DecodeProbeIdentity {
                schema_version: DECODE_ROUND_PROBE_SCHEMA_V2.to_string(),
                request_id: "req-d23".to_string(),
                prefix_digest: "pfx-d23".to_string(),
                routing_policy: "strict_topk".to_string(),
            }),
        };
    let budget = NumericToleranceBudget::default();
    let ref_p = make_probe(2, vec![0.0_f32, 1.0, 3.5, -0.5], vec![(0, 0.6), (1, 0.4)]);
    let d23_clean = verify_decode_round_probe(&ref_p, &ref_p, TuningMode::Exact, &budget)?;
    let d23_nan = verify_decode_round_probe(
        &ref_p,
        &make_probe(
            2,
            vec![0.0_f32, f32::NAN, 3.5, -0.5],
            vec![(0, 0.6), (1, 0.4)],
        ),
        TuningMode::Exact,
        &budget,
    )?;
    let d23_neg_zero = verify_decode_round_probe(
        &ref_p,
        &make_probe(2, vec![-0.0_f32, 1.0, 3.5, -0.5], vec![(0, 0.6), (1, 0.4)]),
        TuningMode::Exact,
        &budget,
    )?;
    let d23_step_mismatch = verify_decode_round_probe(
        &ref_p,
        &make_probe(9, vec![0.0_f32, 1.0, 3.5, -0.5], vec![(0, 0.6), (1, 0.4)]),
        TuningMode::Exact,
        &budget,
    )?;
    let d23_route_nan = verify_decode_round_probe(
        &ref_p,
        &make_probe(
            2,
            vec![0.0_f32, 1.0, 3.5, -0.5],
            vec![(0, f32::NAN), (1, 0.4)],
        ),
        TuningMode::Exact,
        &budget,
    )?;
    out.insert(
        "D23".to_string(),
        json!({
            "op": "bench.decode_round_probe_gate",
            "symbol": "benchmark/bench-correctness/src/decode_gate.rs::verify_decode_round_probe",
            "clean_passed": d23_clean.passed,
            "clean_verdict": format!("{:?}", d23_clean.verdict),
            "nan_passed": d23_nan.passed,
            "nan_verdict": format!("{:?}", d23_nan.verdict),
            "neg_zero_bitwise_exact": d23_neg_zero.bitwise_exact_logits,
            "neg_zero_passed": d23_neg_zero.passed,
            "step_mismatch_passed": d23_step_mismatch.passed,
            "route_nan_passed": d23_route_nan.passed,
        }),
    );

    Ok(out)
}
