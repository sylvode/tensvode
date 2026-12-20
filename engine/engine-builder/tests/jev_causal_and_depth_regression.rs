//! Positive regression suite converted from the N0 JEV baseline counterexamples:
//! 1. VarLoop early-stop isolates depth_cfg=1 slots (0 self-incompatible slots) and escalates via
//!    explicit cold replay matching cold reference state_fingerprint & logits bit-exact.
//! 2. Causal Loop-1 H1 extraction distinguishes reversed token order (`[7, 11, 5]` vs `[11, 7, 5]`)
//!    and matches full decode Loop-1 hidden bit-exact while borrowing frozen head weights (0 clones).
//! 3. Resumable Loop-1 probe (`lm_head_calls == 0`) -> `continue_from_loop1_probe` matches full
//!    3-pass `step_token` logits bit-exact.

#![allow(clippy::unwrap_used)]

use tensvode_engine_builder::{
    inkling2_fused_decode::Inkling2CausalDecodeSession,
    inkling2_fused_math::{embed_inkling2_token_mean, run_inkling2_loop1_fast_pass},
    inkling2_fused_tvqpack::Inkling2WritebackEvalMode,
    inkling2_native_bridge::Inkling2WorkingWeights,
    inkling2_varloop::{Inkling2VarLoopConfig, Inkling2VarLoopRuntime},
};
use tensvode_model_head::{
    BoundedDecisionRequest, JevDomainObjective, JevMoRDecisionHead, WritebackSiteId,
    ZeroInitGatedWritebackModule,
};

#[test]
fn varloop_early_then_deep_replays_cleanly_and_matches_cold_reference_bit_exact() {
    let cfg = Inkling2VarLoopConfig::compact_fixture(6, 16, 4);
    let mut head = JevMoRDecisionHead::try_new_zero_init(6, 2, 1.0, 0.55).unwrap();
    for e in 0..8 {
        head.expert_bias[e * 2] = 4.0;
        head.expert_bias[e * 2 + 1] = -4.0;
    }
    head.domain_bias[JevDomainObjective::LoopContinue.index()] = -6.0;
    head.query_bias[5] = -6.0;
    let req = BoundedDecisionRequest {
        candidate_embeddings: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        ..Default::default()
    };

    let mut live = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
    let shallow = live
        .forward_dual_system_jev(7, 3, &head, &req, None, None)
        .unwrap();
    assert!(shallow.logits.is_none());
    assert_eq!(shallow.lm_head_calls, 0);
    assert_eq!(live.active_depth(), Some(1));

    // Positive assertion: ZERO self-incompatible active state slots after early stop!
    let keys = live.active_state_slot_keys();
    let rejects = keys
        .iter()
        .filter(|&&k| live.validate_slot_access(k, k).is_err())
        .count();
    assert_eq!(
        rejects, 0,
        "early-stop must commit depth_cfg=1 slots with 0 self-incompatible keys"
    );

    // Direct mismatched fixed-depth call still fails closed without explicit replay.
    assert!(live.forward_fixed_passes(8, 3).is_err());

    // Escalation via forward_dual_system_jev triggers explicit cold replay (re_prefill_count == 1)
    // and matches cold 3-pass reference state_fingerprint and logits BIT-EXACT!
    head.query_bias[5] = 6.0;
    let got = live
        .forward_dual_system_jev(8, 3, &head, &req, None, None)
        .unwrap();
    assert_eq!(got.re_prefill_count, 1);
    assert_eq!(got.executed_passes, 3);
    assert_eq!(got.lm_head_calls, 1);

    let mut reference = Inkling2VarLoopRuntime::new(cfg).unwrap();
    reference.forward_fixed_passes(7, 3).unwrap();
    let expected = reference.forward_fixed_passes(8, 3).unwrap();
    let maxdiff = got
        .logits
        .unwrap()
        .iter()
        .zip(&expected.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        maxdiff, 0.0,
        "escalated logits must match cold 3-pass reference bit-exact"
    );
    assert_eq!(
        live.state_fingerprint(),
        reference.state_fingerprint(),
        "escalated state fingerprint must match cold 3-pass reference"
    );
}

#[test]
fn causal_loop1_h1_distinguishes_token_order_and_probe_continuation_matches_full_step() {
    let w = Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
    let proxy = |t: &[u32]| run_inkling2_loop1_fast_pass(&w, embed_inkling2_token_mean(&w, t));
    let causal_loop1 = |t: &[u32]| {
        let mut s = Inkling2CausalDecodeSession::new_with_limit(&w, 16);
        let mut h = Vec::new();
        for &x in t {
            h = s.step_token_loop1_only(&w, x).unwrap();
        }
        h
    };
    let causal_full = |t: &[u32]| {
        let mut s = Inkling2CausalDecodeSession::new_with_limit(&w, 16);
        let mut out = None;
        for &x in t {
            out = Some(
                s.step_token(
                    &w,
                    x,
                    Inkling2WritebackEvalMode::TrainedEmbedded,
                    None,
                    None,
                    false,
                )
                .unwrap(),
            );
        }
        out.unwrap()
    };

    let (a, b) = ([7, 11, 5], [11, 7, 5]);
    let maxdiff = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max)
    };

    // Mean proxy still collides (delta == 0), while causal Loop-1 H1 distinguishes token order
    // AND matches full causal decode's loop1_hidden bit-exact!
    assert_eq!(maxdiff(&proxy(&a), &proxy(&b)), 0.0);
    let h1_a = causal_loop1(&a);
    let h1_b = causal_loop1(&b);
    assert!(
        maxdiff(&h1_a, &h1_b) > 0.01,
        "causal Loop-1 H1 must distinguish reversed token order"
    );
    assert_eq!(
        maxdiff(&h1_a, &causal_full(&a).loop1_hidden),
        0.0,
        "step_token_loop1_only must match full decode loop1_hidden bit-exact"
    );

    // Resumable probe -> continue_from_loop1_probe matches step_token bit-exact with 0 head clones.
    let head = JevMoRDecisionHead::try_new_zero_init(16, 4, 1.0, 0.5).unwrap();
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(
        16,
        16,
        WritebackSiteId {
            layer: 3,
            pass: 2,
            site_name: "loop.pass_end".to_string(),
        },
    )
    .unwrap();
    wb.gate_alpha = 0.25;

    let mut s_full = Inkling2CausalDecodeSession::new_with_limit(&w, 16);
    let mut s_probe = Inkling2CausalDecodeSession::new_with_limit(&w, 16);
    for &tok in &[7_u32, 11] {
        let _ = s_full
            .step_token(
                &w,
                tok,
                Inkling2WritebackEvalMode::TrainedEmbedded,
                Some(&head),
                Some(&wb),
                false,
            )
            .unwrap();
        let _ = s_probe
            .step_token(
                &w,
                tok,
                Inkling2WritebackEvalMode::TrainedEmbedded,
                Some(&head),
                Some(&wb),
                false,
            )
            .unwrap();
    }
    let out_full = s_full
        .step_token(
            &w,
            5,
            Inkling2WritebackEvalMode::TrainedEmbedded,
            Some(&head),
            Some(&wb),
            true,
        )
        .unwrap();
    assert_eq!(
        out_full.head_weight_clones, 0,
        "normal inference must borrow frozen head weights with 0 clones"
    );

    let (mut staged, probe) = s_probe.probe_token_loop1(&w, 5, Some(&head)).unwrap();
    assert_eq!(probe.lm_head_calls, 0);
    assert_eq!(maxdiff(&probe.loop1_hidden, &out_full.loop1_hidden), 0.0);

    let out_cont = staged
        .continue_from_loop1_probe(
            &w,
            probe,
            Inkling2WritebackEvalMode::TrainedEmbedded,
            Some(&wb),
            true,
        )
        .unwrap();
    assert_eq!(
        maxdiff(&out_cont.logits, &out_full.logits),
        0.0,
        "resumed Loop-1 probe continuation must match full 3-pass step_token logits bit-exact"
    );
    assert_eq!(out_cont.writeback_applied, out_full.writeback_applied);
}
