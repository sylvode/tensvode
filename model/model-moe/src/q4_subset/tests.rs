// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
use super::*;
use crate::{GatedSharedExpert, QuantizedQ4ExpertWeights};

fn fixture() -> SparseQuantizedMoeLayer {
    let experts = [1., 2., 4., 8.]
        .into_iter()
        .map(|w| {
            QuantizedQ4ExpertWeights::quantize_from_f32(&[1., -1.], &[1., 1.], &[w, -w], 2, 1)
                .unwrap()
        })
        .collect();
    SparseQuantizedMoeLayer {
        // IDs 0,2,3 tie on x=[1,0]. ID 1 is the strongest and is removed in the mask test.
        router_weight: vec![1., 0., 5., 1., 1., 1., 1., -1.],
        top_k: 2,
        experts,
        shared_expert: Some(GatedSharedExpert {
            hidden_dim: 2,
            intermediate_dim: 1,
            gate_proj: vec![1., 1.],
            up_proj: vec![1., -1.],
            down_proj: vec![3., 2.],
            shared_expert_gate: vec![1., 2.],
        }),
        hidden_dim: 2,
    }
}

#[test]
fn full_permutation_preserves_ties_and_source_ids() {
    let mut source = fixture();
    for k in 1..=4 {
        source.top_k = k;
        let compact = Q4Subset::build(&source, &[3, 2, 1, 0], &[0, 1]).unwrap();
        assert_eq!(compact.source_ids(), &[3, 2, 1, 0]);
        for x in [[1., 0.], [1., 0.5], [0., 0.], [-1., 2.]] {
            assert_eq!(
                compact.forward_token(&x).unwrap(),
                source.forward_token(&x).unwrap()
            );
        }
    }
}

#[test]
fn physical_subset_matches_mask_and_keeps_shared_branch() {
    let source = fixture();
    let compact = Q4Subset::build(&source, &[3, 2, 0], &[2]).unwrap();
    let mut masked = source.clone();
    // All test tokens have first coordinate 1. This finite sentinel removes ID 1
    // before the baseline's top-k without changing any retained logits.
    masked.router_weight[2..4].copy_from_slice(&[-1000., 0.]);
    for x in [[1., 0.], [1., 0.25], [1., -0.5]] {
        let baseline = masked.forward_token(&x).unwrap();
        assert_ne!(baseline.1, source.forward_token(&x).unwrap().1);
        assert_eq!(compact.forward_token(&x).unwrap(), baseline);
    }
    assert_eq!(compact.forward_token(&[1., 0.]).unwrap().1, vec![0, 2]);
    assert_eq!(compact.compact.experts.len(), 3);
    assert_eq!(source.experts.len(), 4);
    assert_eq!(compact.compact.router_weight, vec![1., -1., 1., 1., 1., 0.]);
    assert_eq!(compact.routed_q4_bytes(), 3 * 4 * 18);
    for (slot, &id) in compact.source_ids().iter().enumerate() {
        let a = &compact.compact.experts[slot];
        let b = &source.experts[id];
        assert_eq!(a.gate_proj.blocks, b.gate_proj.blocks);
        assert_eq!(a.up_proj.blocks, b.up_proj.blocks);
        assert_eq!(a.down_proj.blocks, b.down_proj.blocks);
    }
    masked.shared_expert = None;
    assert_ne!(
        compact.forward_token(&[1., 0.]).unwrap().0,
        masked.forward_token(&[1., 0.]).unwrap().0
    );
    let expected = compact.forward_token(&[1., 0.]).unwrap();
    drop(source);
    assert_eq!(compact.forward_token(&[1., 0.]).unwrap(), expected);
}

#[test]
fn invalid_selection_fails_closed() {
    let mut s = fixture();
    for ids in [&[][..], &[1], &[1, 1], &[0, 4], &[0, 1, 2, 3, 4]] {
        assert!(Q4Subset::build(&s, ids, &[]).is_err());
    }
    for protected in [&[1, 1][..], &[2], &[usize::MAX]] {
        assert!(Q4Subset::build(&s, &[0, 1], protected).is_err());
    }
    for k in [0, 3, 5] {
        s.top_k = k;
        assert!(Q4Subset::build(&s, &[0, 1], &[]).is_err());
    }
}

#[test]
fn invalid_weights_and_dimensions_are_rejected_even_on_removed_experts() {
    fn reject(edit: impl FnOnce(&mut SparseQuantizedMoeLayer)) {
        let mut source = fixture();
        edit(&mut source);
        assert!(Q4Subset::build(&source, &[0, 1], &[]).is_err());
    }
    reject(|s| s.hidden_dim = usize::MAX);
    reject(|s| s.router_weight.clear());
    reject(|s| s.router_weight[6] = f32::NAN);
    reject(|s| s.experts[2].up_proj.blocks.clear());
    reject(|s| s.experts[0].gate_proj.in_features = 1);
    reject(|s| s.experts[1].down_proj.out_features = 1);
    reject(|s| s.experts[3].gate_proj.blocks[0].scale_f16 = 0x7c00);
    reject(|s| s.shared_expert.as_mut().unwrap().shared_expert_gate.clear());
    reject(|s| s.shared_expert.as_mut().unwrap().up_proj[0] = f32::INFINITY);
    reject(|s| s.shared_expert.as_mut().unwrap().intermediate_dim = usize::MAX);
}

#[test]
fn checked_inference_rejects_bad_input_overflow_and_nonfinite_output() {
    let mut s = fixture();
    s.shared_expert = None;
    let subset = Q4Subset::build(&s, &[0, 1], &[]).unwrap();
    assert!(subset.forward_token(&[0.]).is_err());
    assert!(subset.forward_token(&[f32::NAN, 0.]).is_err());
    assert!(subset.forward_token(&[f32::INFINITY, 0.]).is_err());
    assert!(matches!(
        subset.forward_token(&[f32::MAX, 0.]),
        Err(CoreError::NumericalFault(_))
    ));
    s.router_weight.fill(0.);
    let subset = Q4Subset::build(&s, &[0, 1], &[]).unwrap();
    assert!(matches!(
        subset.forward_token(&[1e30, 0.]),
        Err(CoreError::NumericalFault(_))
    ));
    assert_eq!(
        subset.forward_token(&[1., 0.]).unwrap(),
        s.forward_token(&[1., 0.]).unwrap()
    );
}
