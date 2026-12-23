//! Adversarial verification & negative-control proofs for `0.6.6` Apple Silicon Metal batched
//! `Inkling-2` `TVQPACK` v5 prefill (`simdgroup_float8x8` BF16 GEMM, `head_dim=128` online-softmax
//! GQA + SWA compaction + 1M `tau` scaling, expert-grouped `Group32Q4` SITU MoE, embedded Loop-1
//! `JevMoRDecisionHead` + `pass=2` writeback) and PRX L1/SSD static-prefix KV reuse.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_types::IsolationDomainId;
use tensvode_engine_builder::inkling2_fused_decode::Inkling2CausalDecodeSession;
use tensvode_engine_builder::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, Inkling2WritebackEvalMode, TvqPackGenerateOptions,
};
use tensvode_engine_builder::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2WorkingWeights,
};
use tensvode_engine_builder::qwen4_ssd_kv_bridge::{
    SsdKvRuntimeOverride, set_ssd_kv_runtime_override,
};
use tensvode_engine_builder::tvqpack_runtime::TvqPackRuntimeEngine;
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};

// Production-aligned vector/tile multiples:
// - `H = 64`, `INTER = 64` (`% 32 == 0`) exercises fast uint-packed Group32Q4 + simdgroup_float8x8
// - `HEAD_DIM = 128` exercises fast float4 online-softmax GQA in `tv_ink2_causal_gqa_attn`
// - `SLIDING_WIN = 12` exercises `tv_ink2_swa_compact_kv` across M = 17, 64, 150
// - `LOG_FLOOR = 16` exercises 1M-context global `tau > 1.0` scaling
const H: usize = 64;
const N_LAYERS: usize = 6;
const LOOP_START: usize = 2;
const LOOP_END: usize = 4;
const NUM_PASSES: usize = 3;
const GATE_RANK: usize = 16;
const N_HEAD: usize = 2;
const N_HEAD_KV: usize = 1;
const HEAD_DIM: usize = 128;
const Q_DIM: usize = N_HEAD * HEAD_DIM;
const KV_DIM: usize = N_HEAD_KV * HEAD_DIM;
const N_EXP: usize = 8;
const TOP_K: usize = 2;
const INTER: usize = 64;
const VOCAB: usize = 96;
const UNPADDED_VOCAB: usize = 88;
const D_REL: usize = 4;
const REL_EXTENT: usize = 12;
const N_CONV: usize = 4;
const SLIDING_WIN: usize = 12;
const ATTN_RES_BLOCK: usize = 4; // layer 3 is global, others SWA

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let d = std::env::temp_dir().join(format!(
        "tv_ink2_066_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32) - 0.5_f32;
        out.push(u * 2.0_f32 * scale);
    }
    out
}

fn build_safetensors_bytes(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (shape, vals)) in tensors {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&data);
    out
}

fn build_production_shaped_fixture(dir: &Path) -> Inkling2WorkingWeights {
    let cfg = serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 1_048_576,
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "vocab_size": VOCAB,
            "unpadded_vocab_size": UNPADDED_VOCAB,
            "num_attention_heads": N_HEAD,
            "num_key_value_heads": N_HEAD_KV,
            "head_dim": HEAD_DIM,
            "d_rel": D_REL,
            "rel_extent": REL_EXTENT,
            "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.20,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 8.0,
            "rel_l2_clip_threshold": 6.0,
            "local_layer_ids": [0, 1, 2, 4, 5],
            "sconv_kernel_size": N_CONV,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": SLIDING_WIN,
            "n_layers_per_attn_res_block": ATTN_RES_BLOCK,
            "n_routed_experts": N_EXP,
            "num_experts_per_tok": TOP_K,
            "intermediate_size": INTER,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 2.5,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": LOOP_START,
                "core_end": LOOP_END,
                "num_passes": NUM_PASSES,
                "gate_rank": GATE_RANK,
                "is_varloop": false
            }
        }
    });

    let mut t: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    t.insert(
        "model.llm.embed.weight".into(),
        (vec![VOCAB, H], det_vec(VOCAB * H, 101, 0.30)),
    );
    t.insert(
        "model.llm.embed_norm.weight".into(),
        (vec![H], vec![1.03; H]),
    );
    t.insert("model.llm.norm.weight".into(), (vec![H], vec![0.97; H]));
    t.insert(
        "model.llm.unembed.weight".into(),
        (vec![VOCAB, H], det_vec(VOCAB * H, 202, 0.25)),
    );
    t.insert(
        "model.llm.attn_res.output_query".into(),
        (vec![H], det_vec(H, 303, 0.20)),
    );

    let core_len = LOOP_END - LOOP_START;
    t.insert(
        "model.llm.middle_cycle_cross_pass_queries".into(),
        (vec![2 * core_len, H], det_vec(2 * core_len * H, 404, 0.25)),
    );
    t.insert(
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        (vec![2 * core_len, H], det_vec(2 * core_len * H, 505, 0.25)),
    );

    for l in 0..N_LAYERS {
        let p = format!("model.llm.layers.{l}");
        let is_swa = l != 3;
        let sb = (l as u64 + 1) * 10_000;

        if l > 0 {
            let q_rows = if is_swa { 1 } else { 3 };
            t.insert(
                format!("model.llm.attn_res.attn_queries.{}", l - 1),
                (
                    if is_swa { vec![H] } else { vec![3, H] },
                    det_vec(q_rows * H, sb + 1, 0.20),
                ),
            );
        }
        t.insert(
            format!("model.llm.attn_res.mlp_queries.{l}"),
            (vec![H], det_vec(H, sb + 2, 0.20)),
        );

        if is_swa {
            t.insert(
                format!("{p}.attn_norm.weight"),
                (vec![H], vec![1.0 + 0.01 * l as f32; H]),
            );
            t.insert(
                format!("{p}.attn.k_sconv.weight"),
                (
                    vec![KV_DIM, 1, N_CONV],
                    det_vec(KV_DIM * N_CONV, sb + 3, 0.20),
                ),
            );
            t.insert(
                format!("{p}.attn.v_sconv.weight"),
                (
                    vec![KV_DIM, 1, N_CONV],
                    det_vec(KV_DIM * N_CONV, sb + 4, 0.20),
                ),
            );
        } else {
            t.insert(format!("{p}.q_input_norm.weight"), (vec![H], vec![1.02; H]));
            t.insert(format!("{p}.k_input_norm.weight"), (vec![H], vec![0.98; H]));
            t.insert(format!("{p}.v_input_norm.weight"), (vec![H], vec![1.04; H]));
            t.insert(
                format!("{p}.attn.k_sconv.static_w"),
                (vec![N_CONV, KV_DIM], det_vec(N_CONV * KV_DIM, sb + 3, 0.20)),
            );
            t.insert(
                format!("{p}.attn.v_sconv.static_w"),
                (vec![N_CONV, KV_DIM], det_vec(N_CONV * KV_DIM, sb + 4, 0.20)),
            );
            t.insert(
                format!("{p}.attn.k_sconv.weight_proj"),
                (
                    vec![N_HEAD_KV * N_CONV, H],
                    det_vec(N_HEAD_KV * N_CONV * H, sb + 5, 0.15),
                ),
            );
            t.insert(
                format!("{p}.attn.v_sconv.weight_proj"),
                (
                    vec![N_HEAD_KV * N_CONV, H],
                    det_vec(N_HEAD_KV * N_CONV * H, sb + 6, 0.15),
                ),
            );
        }

        t.insert(
            format!("{p}.attn.wr_du.weight"),
            (
                vec![N_HEAD * D_REL, H],
                det_vec(N_HEAD * D_REL * H, sb + 16, 0.18),
            ),
        );
        t.insert(
            format!("{p}.attn.rel_l2_clip.scale"),
            (vec![N_HEAD, D_REL], vec![0.85; N_HEAD * D_REL]),
        );
        t.insert(
            format!("{p}.attn.rel_logits_proj.proj"),
            (
                vec![D_REL, REL_EXTENT],
                det_vec(D_REL * REL_EXTENT, sb + 17, 0.20),
            ),
        );

        t.insert(
            format!("{p}.mlp_norm.weight"),
            (vec![H], vec![0.96 + 0.01 * l as f32; H]),
        );
        t.insert(
            format!("{p}.attn.wq_du.weight"),
            (vec![Q_DIM, H], det_vec(Q_DIM * H, sb + 10, 0.15)),
        );
        t.insert(
            format!("{p}.attn.wk_dv.weight"),
            (vec![KV_DIM, H], det_vec(KV_DIM * H, sb + 11, 0.15)),
        );
        t.insert(
            format!("{p}.attn.wv_dv.weight"),
            (vec![KV_DIM, H], det_vec(KV_DIM * H, sb + 12, 0.15)),
        );
        t.insert(
            format!("{p}.attn.wo_ud.weight"),
            (vec![H, Q_DIM], det_vec(H * Q_DIM, sb + 13, 0.15)),
        );
        t.insert(
            format!("{p}.attn.attn_sink_proj.weight"),
            (vec![N_HEAD, H], det_vec(N_HEAD * H, sb + 14, 0.15)),
        );
        t.insert(
            format!("{p}.attn.gate_attn.weight"),
            (vec![Q_DIM, H], det_vec(Q_DIM * H, sb + 15, 0.15)),
        );
        t.insert(
            format!("{p}.attn.q_l2_clip.scale"),
            (vec![N_HEAD, HEAD_DIM], vec![0.90; Q_DIM]),
        );
        t.insert(
            format!("{p}.attn_sconv.weight"),
            (vec![H, 1, N_CONV], det_vec(H * N_CONV, sb + 18, 0.18)),
        );
        t.insert(
            format!("{p}.mlp_sconv.weight"),
            (vec![H, 1, N_CONV], det_vec(H * N_CONV, sb + 19, 0.18)),
        );
        t.insert(
            format!("{p}.mlp.gate.weight"),
            (vec![N_EXP, H], det_vec(N_EXP * H, sb + 20, 0.25)),
        );
        t.insert(
            format!("{p}.mlp.gate.bias"),
            (vec![N_EXP], det_vec(N_EXP, sb + 21, 0.08)),
        );
        t.insert(
            format!("{p}.mlp.experts.w13_weight"),
            (
                vec![N_EXP, 2 * INTER, H],
                det_vec(N_EXP * 2 * INTER * H, sb + 22, 0.14),
            ),
        );
        t.insert(
            format!("{p}.mlp.experts.w2_weight"),
            (
                vec![N_EXP, H, INTER],
                det_vec(N_EXP * H * INTER, sb + 23, 0.14),
            ),
        );

        if (LOOP_START..LOOP_END).contains(&l) {
            for (ci, cname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                let cs = sb + 100 + (ci as u64) * 10;
                t.insert(
                    format!("{p}.controllers.{cname}.down_weight"),
                    (
                        vec![GATE_RANK, 2 * H],
                        det_vec(GATE_RANK * 2 * H, cs + 1, 0.20),
                    ),
                );
                t.insert(
                    format!("{p}.controllers.{cname}.gain_weight"),
                    (vec![H, GATE_RANK], det_vec(H * GATE_RANK, cs + 2, 0.20)),
                );
                t.insert(
                    format!("{p}.controllers.{cname}.forget_weight"),
                    (vec![H, GATE_RANK], det_vec(H * GATE_RANK, cs + 3, 0.20)),
                );
            }
        }
    }

    let hf_dir = dir.join("hf");
    std::fs::create_dir_all(&hf_dir).unwrap();
    std::fs::write(hf_dir.join("config.json"), cfg.to_string()).unwrap();
    std::fs::write(
        hf_dir.join("model.safetensors"),
        build_safetensors_bytes(&t),
    )
    .unwrap();
    Inkling2WorkingWeights::open_hf_safetensors(&hf_dir, None).unwrap()
}

fn export_with_trained_writeback(weights: &Inkling2WorkingWeights, pkg_dir: &Path) {
    let head = JevMoRDecisionHead::try_new_seeded(H, 8, 1.5, 0.45, 0x0660_CAFE).unwrap();
    let site = WritebackSiteId {
        layer: LOOP_END - 1,
        pass: 2,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(H, 16, site).unwrap();
    wb.gate_alpha = -0.64; // Matches production Inkling-2-Mini TVQPACK v5 trained gate_alpha!
    for (idx, v) in wb.proj_weight.iter_mut().enumerate() {
        *v = (((idx * 17 + 7) % 23) as f32 - 11.0) * 0.04;
    }
    let mut bundle = head
        .to_head_bundle(
            "ink2-066-prefill-head",
            &weights.base_sha256,
            "graph-066",
            "obs-066",
            "test-066",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();
    weights
        .export_to_tvqpack(pkg_dir, None, Some(&bundle))
        .unwrap();
}

fn round_dense_weights_to_bf16(weights: &mut Inkling2WorkingWeights) {
    let round_slice = |xs: &mut [f32]| {
        for v in xs.iter_mut() {
            let bits = v.to_bits();
            if (bits & 0x7FFF_FFFF) <= 0x7F80_0000 {
                let lsb = (bits >> 16) & 1;
                let r = bits.wrapping_add(0x7FFF_u32 + lsb) & 0xFFFF_0000;
                *v = f32::from_bits(r);
            }
        }
    };
    round_slice(&mut weights.lm_head);
    for l in &mut weights.layers {
        round_slice(&mut l.wq_du);
        round_slice(&mut l.wk_dv);
        round_slice(&mut l.wv_dv);
        round_slice(&mut l.wo_ud);
        round_slice(&mut l.router_weight);
        round_slice(&mut l.causal.attn_sink_proj);
        if let Some(ref mut r) = l.causal.attn_rel_proj {
            round_slice(r);
        }
        if let Some(ref mut g) = l.causal.attn_gate_proj {
            round_slice(g);
        }
    }
    for lw in &mut weights.causal_global.loop_layers {
        for c in &mut lw.ctrls {
            round_slice(&mut c.ctrl_down);
            round_slice(&mut c.ctrl_gain);
            round_slice(&mut c.ctrl_forget);
        }
    }
}

fn max_finite_logit_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0.0_f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if i >= UNPADDED_VOCAB {
            assert_eq!(x, f32::NEG_INFINITY);
            assert_eq!(y, f32::NEG_INFINITY);
            continue;
        }
        assert!(x.is_finite() && y.is_finite(), "non-finite logit at {i}");
        mx = mx.max((x - y).abs());
    }
    mx
}

#[test]
fn batched_metal_prefill_matches_sequential_and_bf16_cpu_within_2e3_and_passes_negative_controls() {
    let base = tmp_dir("prefill_parity");
    let raw_weights = build_production_shaped_fixture(&base);
    let pkg_dir = base.join("tvqpack");
    export_with_trained_writeback(&raw_weights, &pkg_dir);

    let rt = Inkling2FusedRuntime::open_tvqpack_dir(&pkg_dir).unwrap();
    assert_eq!(rt.parent_reads(), 0);
    assert_eq!(rt.context_length(), INKLING2_CONTEXT_BASELINE_1M as usize);
    let head_opt = rt.embedded_jev_head().map(|(h, _)| h);
    let wb_opt = rt.embedded_writeback();
    assert!(head_opt.is_some() && wb_opt.is_some());

    // Build exact CPU reference weights matching the active device's dense weight precision:
    // BF16-rounded dense weights for `metal-resident` / `cuda-resident`, full FP32 for `cpu`.
    let mut ref_cpu_weights = rt.weights().clone();
    if rt.causal_decode_device() != "cpu" {
        round_dense_weights_to_bf16(&mut ref_cpu_weights);
    }

    // Test batch lengths crossing M=1, M=3 (gemv4 + grouped MoE), M=17 (gemm32 + BM=16 MoE + SWA=12),
    // M=64 (2x gemm32 tiles + 1M tau > 1), and M=150 (crossing 128-token outer chunk boundary).
    for &seq_len in &[1_usize, 3, 17, 64, 150] {
        let prompt: Vec<u32> = (0..seq_len)
            .map(|i| ((i * 13 + 5) % UNPADDED_VOCAB) as u32)
            .collect();

        // 1) Batched Metal (or active runtime) prefill
        let batched = rt
            .forward_causal_tokens_with_mode(&prompt, Inkling2WritebackEvalMode::TrainedEmbedded)
            .unwrap();
        assert!(batched.writeback_applied);
        assert!((batched.writeback_gate_alpha - (-0.64)).abs() < 1e-6);

        // 2) Sequential step-by-step M=1 runtime execution
        let mut seq_sess = rt.start_causal_session();
        let mut seq_last = None;
        for (idx, &tok) in prompt.iter().enumerate() {
            let step = rt
                .step_causal_session(
                    &mut seq_sess,
                    tok,
                    Inkling2WritebackEvalMode::TrainedEmbedded,
                    idx + 1 == seq_len,
                )
                .unwrap();
            if idx + 1 == seq_len {
                seq_last = Some(step);
            }
        }
        let seq_out = seq_last.unwrap();

        // 3) Exact CPU reference session matching active device precision
        let mut cpu_sess = Inkling2CausalDecodeSession::new(&ref_cpu_weights);
        let mut cpu_last = None;
        for (idx, &tok) in prompt.iter().enumerate() {
            let step = cpu_sess
                .step_token(
                    &ref_cpu_weights,
                    tok,
                    Inkling2WritebackEvalMode::TrainedEmbedded,
                    head_opt,
                    wb_opt,
                    idx + 1 == seq_len,
                )
                .unwrap();
            if idx + 1 == seq_len {
                cpu_last = Some(step);
            }
        }
        let cpu_out = cpu_last.unwrap();

        let diff_vs_seq = max_finite_logit_diff(&batched.logits, &seq_out.logits);
        let diff_vs_cpu = max_finite_logit_diff(&batched.logits, &cpu_out.logits);
        let dec_diff = batched
            .decision_16d
            .iter()
            .zip(cpu_out.decision_16d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "[0.6.6 prefill parity M={seq_len:3}] device={} diff_vs_seq_m1={diff_vs_seq:.6} diff_vs_bf16_cpu={diff_vs_cpu:.6} dec16d_diff={dec_diff:.6}",
            rt.causal_decode_device()
        );
        assert!(
            diff_vs_seq <= 2e-3,
            "M={seq_len}: batched vs sequential M=1 max diff {diff_vs_seq} exceeded 2e-3"
        );
        assert!(
            diff_vs_cpu <= 2e-3,
            "M={seq_len}: batched vs BF16 CPU reference max diff {diff_vs_cpu} exceeded 2e-3"
        );
        assert!(
            dec_diff <= 2e-3,
            "M={seq_len}: Loop-1 JEV 16D decision signal diff {dec_diff} exceeded 2e-3"
        );
    }

    // Batched Loop-1 Zone-A/Zone-C parity (`1` MTLCommandBuffer per 128-token tile).
    let zone_a_text = "system alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
    let zone_c_text = "user query inspect status omega sigma tau phi chi psi";
    let (za_toks, za_len) = rt.pin_zone_a_prefix_text(zone_a_text).unwrap();
    assert!(za_len >= 10);
    let l1_warm = rt
        .extract_loop1_hidden_with_zone_a(&za_toks, zone_c_text)
        .unwrap();
    assert_eq!(l1_warm.cached_prefix_tokens, za_len);
    let full_text = format!("{zone_a_text} {zone_c_text}");
    let l1_cold = rt
        .extract_loop1_hidden_with_zone_a(&[], &full_text)
        .unwrap();
    let l1_warm_vs_cold = l1_warm
        .hidden
        .iter()
        .zip(l1_cold.hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        l1_warm_vs_cold <= 2e-3,
        "Zone-A warm vs cold Loop-1 diff {l1_warm_vs_cold} exceeded 2e-3"
    );

    // NEGATIVE CONTROL 1: Perturbing 1 token in the first 128-token chunk of a 150-token prompt
    // MUST change terminal logits via global layer 3 & recurrent short-convs (`diff >> 2e-3`).
    let prompt_150: Vec<u32> = (0..150)
        .map(|i| ((i * 13 + 5) % UNPADDED_VOCAB) as u32)
        .collect();
    let mut prompt_150_perturbed = prompt_150.clone();
    prompt_150_perturbed[41] = (prompt_150_perturbed[41] + 7) % (UNPADDED_VOCAB as u32);
    let base_150 = rt
        .forward_causal_tokens_with_mode(&prompt_150, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let pert_tok_150 = rt
        .forward_causal_tokens_with_mode(
            &prompt_150_perturbed,
            Inkling2WritebackEvalMode::TrainedEmbedded,
        )
        .unwrap();
    let tok_pert_diff = max_finite_logit_diff(&base_150.logits, &pert_tok_150.logits);
    assert!(
        tok_pert_diff > 2e-2,
        "negative control failed: 1-token perturbation inside chunk 0 did not alter logits (diff={tok_pert_diff})"
    );

    // NEGATIVE CONTROL 2: Mutating a middle looped-core layer weight in exported TVQPACK v5 MUST
    // fail parity on independent runtime reload (`diff >> 2e-3`).
    let mut mutated_weights = raw_weights;
    for v in mutated_weights.layers[LOOP_START].wq_du.iter_mut().take(H) {
        *v += 0.75;
    }
    let bad_pkg_dir = base.join("tvqpack_mutated");
    export_with_trained_writeback(&mutated_weights, &bad_pkg_dir);
    let bad_rt = Inkling2FusedRuntime::open_tvqpack_dir(&bad_pkg_dir).unwrap();
    let pert_weight_150 = bad_rt
        .forward_causal_tokens_with_mode(&prompt_150, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let weight_pert_diff = max_finite_logit_diff(&base_150.logits, &pert_weight_150.logits);
    assert!(
        weight_pert_diff > 2e-2,
        "negative control failed: middle-layer weight mutation did not fail parity (diff={weight_pert_diff})"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn prx_static_prefix_kv_reuse_hits_l1_and_ssd_and_rejects_1tok_perturbation_and_cross_domain() {
    let base = tmp_dir("prx_prefix_kv");
    let raw_weights = build_production_shaped_fixture(&base);
    let pkg_dir = base.join("tvqpack");
    let ssd_dir = base.join("ssd_kv");
    export_with_trained_writeback(&raw_weights, &pkg_dir);

    // Configure `--kv-cache-dir` equivalent override before opening the runtime.
    set_ssd_kv_runtime_override(Some(SsdKvRuntimeOverride {
        cache_dir: Some(ssd_dir.clone()),
        max_mib: Some(64),
    }));

    let eng = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let cold_ref_eng = {
        set_ssd_kv_runtime_override(None);
        TvqPackRuntimeEngine::open(&pkg_dir).unwrap()
    };
    assert_eq!(eng.context_length(), INKLING2_CONTEXT_BASELINE_1M as usize);

    // Construct a realistic multi-chunk (>140 tokens) PRX static prefix (`system + tools`).
    let tools_schema = (0..18)
        .map(|i| format!("tool_spec_{i} ReadFile WriteFile BashExec SearchRepo arg_path_{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let static_prefix = format!(
        "<|message_system|><|content_text|>Thinking effort level: 0\n\n# Tools\n<tools>\n{tools_schema}\n</tools><|end_message|><|message_system|><|content_text|>You are PRX autonomous coding agent revision_v1 operating under strict verification gates.<|end_message|>"
    );
    let expected_prefix_tokens = eng
        .real_inkling2_engine()
        .unwrap()
        .tokenize_text(&static_prefix)
        .unwrap()
        .len();
    assert!(
        expected_prefix_tokens > 130,
        "static prefix must span >1 prefill chunk (got {expected_prefix_tokens} tokens)"
    );

    let turn1_prompt = format!(
        "{static_prefix}<|message_user|><|content_text|>Analyze prefill bottleneck in module alpha<|end_message|><|message_model|><|content_text|>"
    );
    let turn2_prompt = format!(
        "{static_prefix}<|message_user|><|content_text|>Implement static prefix KV snapshot reuse in module beta<|end_message|><|message_model|><|content_text|>"
    );

    let opts = TvqPackGenerateOptions {
        max_tokens: 4,
        temperature: 0.0,
        shared_prefix_hint: Some(static_prefix.clone()),
        ..TvqPackGenerateOptions::default()
    };
    let dom_a = IsolationDomainId::authorized_public();

    // 1) Turn 1 (Cold): populates both L1 RAM prefix cache and L2 `--kv-cache-dir` SSD KV.
    let r1 = eng
        .generate_tokens_streaming_with_options(dom_a, &turn1_prompt, &opts, None, None)
        .unwrap();
    let st1 = eng.prefix_cache_stats().unwrap();
    assert_eq!(r1.restored_prefix, 0);
    assert_eq!(st1.hits, 0);
    assert_eq!(st1.misses, 1);
    assert!(st1.inserts >= 1);

    // 2) Turn 2 (Warm L1 RAM Hit): identical static prefix + new user query B!
    let r2_warm = eng
        .generate_tokens_streaming_with_options(dom_a, &turn2_prompt, &opts, None, None)
        .unwrap();
    let st2 = eng.prefix_cache_stats().unwrap();
    assert_eq!(
        r2_warm.restored_prefix, expected_prefix_tokens,
        "Turn 2 must restore exact static prefix token count"
    );
    assert_eq!(st2.hits, 1);
    assert_eq!(st2.misses, 1);

    // Verify exact greedy output parity against a cold engine with zero cached prefixes.
    let cold_opts = TvqPackGenerateOptions {
        max_tokens: 4,
        temperature: 0.0,
        shared_prefix_hint: None,
        ..TvqPackGenerateOptions::default()
    };
    let r2_cold = cold_ref_eng
        .generate_tokens_streaming_with_options(dom_a, &turn2_prompt, &cold_opts, None, None)
        .unwrap();
    assert_eq!(r2_cold.restored_prefix, 0);
    assert_eq!(
        r2_warm.text, r2_cold.text,
        "warm static-prefix Turn 2 output must match cold Turn 2 exactly"
    );

    // 3) Cross-restart L2 SSD KV Hit: open a fresh runtime with empty L1 RAM pointing at `ssd_dir`.
    set_ssd_kv_runtime_override(Some(SsdKvRuntimeOverride {
        cache_dir: Some(ssd_dir.clone()),
        max_mib: Some(64),
    }));
    let reopened_eng = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    set_ssd_kv_runtime_override(None);
    assert_eq!(reopened_eng.prefix_cache_stats().unwrap().cached_entries, 0);
    let r2_ssd = reopened_eng
        .generate_tokens_streaming_with_options(dom_a, &turn2_prompt, &opts, None, None)
        .unwrap();
    let st_reopened = reopened_eng.prefix_cache_stats().unwrap();
    let ssd_st = reopened_eng.ssd_kv_stats().unwrap();
    assert_eq!(r2_ssd.restored_prefix, expected_prefix_tokens);
    assert_eq!(st_reopened.hits, 1);
    assert_eq!(st_reopened.ssd_promotions, 1);
    assert!(ssd_st.hits >= 1);
    assert_eq!(r2_ssd.text, r2_cold.text);

    // 4) NEGATIVE CONTROL A: 1-token perturbation inside the static system prompt MUST record a
    //    cache miss (`restored_prefix == 0`, `misses + 1`) and recompute cleanly!
    let perturbed_prefix = static_prefix.replace("revision_v1", "revision_v2");
    assert_ne!(perturbed_prefix, static_prefix);
    let turn3_perturbed_prompt = format!(
        "{perturbed_prefix}<|message_user|><|content_text|>Implement static prefix KV snapshot reuse in module beta<|end_message|><|message_model|><|content_text|>"
    );
    let opts_perturbed = TvqPackGenerateOptions {
        max_tokens: 4,
        temperature: 0.0,
        shared_prefix_hint: Some(perturbed_prefix),
        ..TvqPackGenerateOptions::default()
    };
    let r3 = eng
        .generate_tokens_streaming_with_options(
            dom_a,
            &turn3_perturbed_prompt,
            &opts_perturbed,
            None,
            None,
        )
        .unwrap();
    let st3 = eng.prefix_cache_stats().unwrap();
    assert_eq!(
        r3.restored_prefix, 0,
        "1-token perturbed static prefix must NOT falsely hit Turn 1/2 cached KV"
    );
    assert_eq!(st3.misses, 2, "perturbed static prefix must record a miss");
    let r3_cold = cold_ref_eng
        .generate_tokens_streaming_with_options(
            dom_a,
            &turn3_perturbed_prompt,
            &cold_opts,
            None,
            None,
        )
        .unwrap();
    assert_eq!(r3.text, r3_cold.text);

    // 5) NEGATIVE CONTROL B: Cross-domain (`IsolationDomainId`) request with identical Turn 2
    //    static prefix MUST NOT hit Domain A's cached KV!
    let dom_b = IsolationDomainId::try_private(404).unwrap();
    let r_dom_b = eng
        .generate_tokens_streaming_with_options(dom_b, &turn2_prompt, &opts, None, None)
        .unwrap();
    assert_eq!(
        r_dom_b.restored_prefix, 0,
        "cross-domain request must never reuse another domain's prefix KV"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[ignore = "requires local 18.81 GiB Inkling-2-Mini TVQPACK v5 via TV_BENCH_INKLING2_TVQPACK_DIR"]
fn real_hw_1m_context_inkling2_mini_tvqpack_v5_prefill_and_prx_prefix_benchmark() {
    use std::path::PathBuf;
    use std::time::Instant;

    let raw_dir = std::env::var("TV_BENCH_INKLING2_TVQPACK_DIR")
        .expect("set TV_BENCH_INKLING2_TVQPACK_DIR to real Inkling-2-Mini TVQPACK v5 dir");
    let pkg_dir = PathBuf::from(raw_dir);
    let scratch = tmp_dir("real_hw_bench_ssd");
    let ssd_dir = scratch.join("ssd_kv");

    set_ssd_kv_runtime_override(Some(SsdKvRuntimeOverride {
        cache_dir: Some(ssd_dir),
        max_mib: Some(4096),
    }));
    let t_load = Instant::now();
    let eng = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    set_ssd_kv_runtime_override(None);

    let rt = eng.real_inkling2_engine().unwrap();
    assert_eq!(eng.parent_reads(), 0);
    assert_eq!(
        rt.context_length(),
        INKLING2_CONTEXT_BASELINE_1M as usize,
        "1M context baseline must remain strictly enforced"
    );
    let caps = rt.backend_capabilities();
    let unpadded = rt.spec().effective_unpadded_vocab();
    eprintln!(
        "\n=== [Tensvode 0.6.6 Real Hardware Benchmark] ===\ndevice={} context_baseline={} load_s={load_s:.2} writeback_batch_prefill={} unpadded_vocab={unpadded}",
        rt.causal_decode_device(),
        rt.context_length(),
        caps.writeback_batch_prefill
    );

    // -------------------------------------------------------------------------
    // A. Exact 199-byte Pelican-on-Bicycle SVG prompt:
    //    0.6.5 sequential Metal vs 0.6.6 batched Metal parity + speedup + decode
    // -------------------------------------------------------------------------
    let prompt_199b = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Create a clean standalone SVG of a pelican riding a bicycle.<|end_message|><|message_model|>\n\n";
    assert_eq!(
        prompt_199b.len(),
        199,
        "must match exact 199-byte benchmark size"
    );
    let ids_199b = rt.tokenize_text(prompt_199b).unwrap();

    // Warm up Metal PSOs with a 2-token dry run before timed measurements.
    let _ = rt
        .forward_causal_tokens_with_mode(&ids_199b[..2], Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();

    let t_seq = Instant::now();
    let seq_199 = rt
        .forward_causal_tokens_sequential_ref(&ids_199b, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let seq_199_ms = t_seq.elapsed().as_secs_f64() * 1000.0;
    let seq_199_tps = (ids_199b.len() as f64) / (seq_199_ms / 1000.0);

    let t_bat = Instant::now();
    let bat_199 = rt
        .forward_causal_tokens_with_mode(&ids_199b, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let bat_199_ms = t_bat.elapsed().as_secs_f64() * 1000.0;
    let bat_199_tps = (ids_199b.len() as f64) / (bat_199_ms / 1000.0);

    let mut max_diff_199 = 0.0_f32;
    let mut seq_argmax = 0_usize;
    let mut bat_argmax = 0_usize;
    for i in 0..unpadded {
        let a = seq_199.logits[i];
        let b = bat_199.logits[i];
        assert!(a.is_finite() && b.is_finite());
        max_diff_199 = max_diff_199.max((a - b).abs());
        if a > seq_199.logits[seq_argmax] {
            seq_argmax = i;
        }
        if b > bat_199.logits[bat_argmax] {
            bat_argmax = i;
        }
    }
    eprintln!(
        "[199 B Prompt ({} toks)] 0.6.5_seq={seq_199_ms:.1}ms ({seq_199_tps:.2} tok/s) -> 0.6.6_batched={bat_199_ms:.1}ms ({bat_199_tps:.2} tok/s, {:.1}x) | max_logit_diff={max_diff_199:.6} seq_argmax={seq_argmax} bat_argmax={bat_argmax}",
        ids_199b.len(),
        seq_199_ms / bat_199_ms.max(1e-6)
    );
    assert!(
        max_diff_199 <= 2e-3,
        "real 18.81 GiB model batched vs sequential max logit diff {max_diff_199} exceeded 2e-3"
    );
    assert_eq!(seq_argmax, bat_argmax);

    eng.clear_prefix_cache();
    let gen_199 = eng
        .generate_tokens_streaming_with_options(
            IsolationDomainId::authorized_public(),
            prompt_199b,
            &TvqPackGenerateOptions {
                max_tokens: 16,
                temperature: 0.0,
                ..TvqPackGenerateOptions::default()
            },
            None,
            None,
        )
        .unwrap();
    eprintln!(
        "[199 B E2E Decode] ttft_ms={:.1} decode_tok_s={:.2} gen_toks={} sample={:?}",
        gen_199.ttft_ms, gen_199.decode_tok_s, gen_199.generated_token_count, gen_199.text
    );

    // -------------------------------------------------------------------------
    // B. ~4K-Token Realistic Engineering Context Prefill Benchmark
    // -------------------------------------------------------------------------
    let mut chunk_4k = String::with_capacity(18_000);
    chunk_4k.push_str("<|message_user|><|content_text|>");
    for idx in 0..150 {
        chunk_4k.push_str(&format!(
            "pub fn module_handler_{idx:03}(ctx: &ExecContext, req_id: u64, limit: usize) -> Result<Response, CoreError> {{ validate_bounds(req_id, limit)?; }}\n"
        ));
    }
    chunk_4k.push_str(
        "Summarize the validation contract.<|end_message|><|message_model|><|content_text|>",
    );
    let mut ids_4k = rt.tokenize_text(&chunk_4k).unwrap();
    ids_4k.truncate(4096);
    let t_4k = Instant::now();
    let out_4k = rt
        .forward_causal_tokens_with_mode(&ids_4k, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let ms_4k = t_4k.elapsed().as_secs_f64() * 1000.0;
    let tps_4k = (ids_4k.len() as f64) / (ms_4k / 1000.0);
    assert!(out_4k.logits[0].is_finite());
    eprintln!(
        "[4K Prompt ({} toks, {} B)] 0.6.5_est={:.1}s ({seq_199_tps:.2} tok/s) -> 0.6.6_batched={ms_4k:.1}ms ({tps_4k:.2} tok/s, {:.1}x)",
        ids_4k.len(),
        chunk_4k.len(),
        (ids_4k.len() as f64) / seq_199_tps.max(1e-6),
        tps_4k / seq_199_tps.max(1e-6)
    );

    // -------------------------------------------------------------------------
    // C. ~9K-Token (~35,817 B) PRX Static-Prefix (`system + 24 tools`) Benchmark:
    //    Cold Turn 1 -> Warm L1 Turn 2 -> Warm SSD Turn 2b -> 1-Token Perturbed Turn 3
    // -------------------------------------------------------------------------
    let mut prx_static = String::with_capacity(36_500);
    prx_static.push_str(
        "<|message_system|><|content_text|>Thinking effort level: 0\n\n# Tools\nYou may call one or more functions to complete the user task.\n<tools>\n",
    );
    for t_idx in 0..32 {
        prx_static.push_str(&format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"prx_workspace_tool_{t_idx:02}\",\"description\":\"Execute deterministic workspace inspection, AST symbol lookup, cargo test verification, or atomic diff patch step {t_idx:02} with strict write-boundary enforcement and zero silent fallback.\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"target_path\":{{\"type\":\"string\",\"description\":\"Workspace-relative file or directory path for operation {t_idx:02}\"}},\"line_start\":{{\"type\":\"integer\",\"description\":\"1-indexed start line for slice {t_idx:02}\"}},\"line_end\":{{\"type\":\"integer\",\"description\":\"1-indexed inclusive end line for slice {t_idx:02}\"}},\"strict_verify\":{{\"type\":\"boolean\",\"description\":\"Fail closed on mismatch for tool {t_idx:02}\"}}}},\"required\":[\"target_path\",\"strict_verify\"]}}}}}}\n"
        ));
    }
    prx_static.push_str(
        "</tools>\nFor each function call, emit:\n<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": {<args>}}\n</tool_call><|end_message|><|message_system|><|content_text|>You are PRX autonomous software engineer policy_rev_101. Obey the 1M context baseline, verify every edit with cargo clippy and unit tests, and never emit placeholder implementations.\n",
    );
    while prx_static.len() < 35_550 {
        prx_static.push_str(
            "- Verification rule: inspect call sites before editing, keep functions concise, preserve exact wire formats, and run negative controls proving sensitivity.\n",
        );
    }
    prx_static.push_str("<|end_message|>");

    let turn1_9k = format!(
        "{prx_static}<|message_user|><|content_text|>Inspect metal_inkling2_causal_prefill.rs and report the prefill tile size.<|end_message|><|message_model|><|content_text|>"
    );
    let turn2_9k = format!(
        "{prx_static}<|message_user|><|content_text|>Now verify static prefix KV cache hit stats on Turn 2 in inkling2_ssd_kv.rs.<|end_message|><|message_model|><|content_text|>"
    );

    let ids_9k = rt.tokenize_text(&turn1_9k).unwrap();
    let static_tok_len = rt.tokenize_text(&prx_static).unwrap().len();

    // C1. Pure 9K batched prefill throughput (no SSD file write overhead)
    let t_9k_pure = Instant::now();
    let out_9k_pure = rt
        .forward_causal_tokens_with_mode(&ids_9k, Inkling2WritebackEvalMode::TrainedEmbedded)
        .unwrap();
    let ms_9k_pure = t_9k_pure.elapsed().as_secs_f64() * 1000.0;
    let tps_9k_pure = (ids_9k.len() as f64) / (ms_9k_pure / 1000.0);
    assert!(out_9k_pure.logits[0].is_finite());
    eprintln!(
        "[9K PRX Pure Prefill ({} toks, {} B, static_prefix={} toks)] 0.6.5_est={:.1}s ({seq_199_tps:.2} tok/s) -> 0.6.6_batched={ms_9k_pure:.1}ms ({tps_9k_pure:.2} tok/s, {:.1}x)",
        ids_9k.len(),
        turn1_9k.len(),
        static_tok_len,
        (ids_9k.len() as f64) / seq_199_tps.max(1e-6),
        tps_9k_pure / seq_199_tps.max(1e-6)
    );

    // C2. Turn 1 Cold E2E (prefills 9K + populates L1 RAM & L2 `--kv-cache-dir` SSD KV)
    eng.clear_prefix_cache();
    let dom = IsolationDomainId::authorized_public();
    let prx_opts = TvqPackGenerateOptions {
        max_tokens: 6,
        temperature: 0.0,
        shared_prefix_hint: Some(prx_static.clone()),
        ..TvqPackGenerateOptions::default()
    };
    let r1 = eng
        .generate_tokens_streaming_with_options(dom, &turn1_9k, &prx_opts, None, None)
        .unwrap();
    let st1 = eng.prefix_cache_stats().unwrap();
    assert_eq!(r1.restored_prefix, 0);
    eprintln!(
        "[9K PRX Turn 1 Cold (L1+SSD save)] prompt_toks={} restored={} ttft_ms={:.1} decode_tok_s={:.2} hits={} misses={} sample={:?}",
        r1.prompt_tokens,
        r1.restored_prefix,
        r1.ttft_ms,
        r1.decode_tok_s,
        st1.hits,
        st1.misses,
        r1.text
    );

    // C3. Turn 2 Warm L1 RAM Static-Prefix Hit (identical ~8.6K static prefix + different user query B)
    let r2_l1 = eng
        .generate_tokens_streaming_with_options(dom, &turn2_9k, &prx_opts, None, None)
        .unwrap();
    let st2 = eng.prefix_cache_stats().unwrap();
    assert_eq!(r2_l1.restored_prefix, static_tok_len);
    assert!(st2.hits >= 1);
    assert!(r2_l1.ttft_ms < r1.ttft_ms * 0.20);
    eprintln!(
        "[9K PRX Turn 2 Warm L1 Hit] prompt_toks={} restored={} ttft_ms={:.1} ({:.1}x faster vs Turn 1) decode_tok_s={:.2} hits={} misses={} sample={:?}",
        r2_l1.prompt_tokens,
        r2_l1.restored_prefix,
        r2_l1.ttft_ms,
        r1.ttft_ms / r2_l1.ttft_ms.max(1e-3),
        r2_l1.decode_tok_s,
        st2.hits,
        st2.misses,
        r2_l1.text
    );

    // C4. Turn 2b Warm L2 SSD KV Hit (drop L1 RAM cache -> restore ~880 MiB snapshot from NVMe SSD)
    eng.clear_prefix_cache();
    assert_eq!(eng.prefix_cache_stats().unwrap().cached_entries, 0);
    let r2_ssd = eng
        .generate_tokens_streaming_with_options(dom, &turn2_9k, &prx_opts, None, None)
        .unwrap();
    let st_ssd = eng.prefix_cache_stats().unwrap();
    let ssd_bridge_st = eng.ssd_kv_stats().unwrap();
    assert_eq!(r2_ssd.restored_prefix, static_tok_len);
    assert!(st_ssd.ssd_promotions >= 1);
    assert!(ssd_bridge_st.hits >= 1);
    assert_eq!(r2_ssd.text, r2_l1.text);
    eprintln!(
        "[9K PRX Turn 2b Warm SSD Hit] prompt_toks={} restored={} ttft_ms={:.1} ({:.1}x faster vs Turn 1) ssd_hits={} ssd_promotions={}",
        r2_ssd.prompt_tokens,
        r2_ssd.restored_prefix,
        r2_ssd.ttft_ms,
        r1.ttft_ms / r2_ssd.ttft_ms.max(1e-3),
        ssd_bridge_st.hits,
        st_ssd.ssd_promotions
    );

    // C5. Turn 3 Negative Control: 1-token perturbation inside ~8.6K PRX static prefix -> MUST MISS!
    let perturbed_static = prx_static.replace("policy_rev_101", "policy_rev_102");
    assert_ne!(perturbed_static, prx_static);
    let turn3_perturbed = format!(
        "{perturbed_static}<|message_user|><|content_text|>Now verify static prefix KV cache hit stats on Turn 2 in inkling2_ssd_kv.rs.<|end_message|><|message_model|><|content_text|>"
    );
    let misses_before = eng.prefix_cache_stats().unwrap().misses;
    let r3 = eng
        .generate_tokens_streaming_with_options(
            dom,
            &turn3_perturbed,
            &TvqPackGenerateOptions {
                max_tokens: 4,
                temperature: 0.0,
                shared_prefix_hint: Some(perturbed_static),
                ..TvqPackGenerateOptions::default()
            },
            None,
            None,
        )
        .unwrap();
    let st3 = eng.prefix_cache_stats().unwrap();
    assert_eq!(r3.restored_prefix, 0);
    assert_eq!(st3.misses, misses_before + 1);
    eprintln!(
        "[9K PRX Turn 3 Negative Control (1-tok perturbed prefix)] restored={} misses={}->{}: MISS + CLEAN RECOMPUTE VERIFIED (ttft_ms={:.1} sample={:?})",
        r3.restored_prefix, misses_before, st3.misses, r3.ttft_ms, r3.text
    );

    let _ = std::fs::remove_dir_all(&scratch);
}
