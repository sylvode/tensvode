//! Shared deterministic test fixtures for `tensvode-quant-ops` unit tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::*;
use std::collections::BTreeMap;
use tensvode_quant_ir::{
    ActivationQuantProtocol, Binding, ExpertOrigin, ParamKey, ParamRole, QuantPortSpec, QuantSpec,
    ResidencyKind,
};

pub(crate) fn make_port(dtype: DType, shape: Vec<u64>, domain: QuantDomain) -> QuantPortSpec {
    QuantPortSpec {
        dtype,
        shape,
        domain,
        device: "cpu:0".to_string(),
        layout_id: "linear_dense".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    }
}

pub(crate) fn make_param_key(node: &str, role: ParamRole, alias_group: Option<&str>) -> ParamKey {
    ParamKey {
        source_model_rev: "rev-test-v1".to_string(),
        source_content_sha256: Digest::hash_domain("test_src", node.as_bytes()),
        logical_node_id: node.to_string(),
        layer_idx: Some(0),
        role,
        expert_origin: ExpertOrigin::None,
        row_range: None,
        col_range: None,
        alias_group: alias_group.map(ToString::to_string),
    }
}

pub(crate) fn make_tied_binding(alias_group: Option<&str>, role: ParamRole) -> Binding {
    let pk = make_param_key("tok_embed", role, alias_group);
    let spec = QuantSpec {
        format_id: "tv.sym_int4_v1".to_string(),
        domain: QuantDomain::Weight,
        group_size: 32,
        bits_x100: 400,
        transform: None,
        correction: None,
        residual_stages: 0,
        codebook_digest: None,
    };
    Binding {
        param_key: pk,
        variant_id: Digest::hash_domain("test_var", b"embed_v1"),
        spec,
        residency: ResidencyKind::Resident,
    }
}

/// §6 Micro-expert golden fixture (`4 -> 3 -> 4`, `G = 32`, `x = [1, -1, 2, 0]`,
/// truth `y ~= [0.731059, 0.268941, 3.523188, 4.523188]`).
pub(crate) fn micro_expert_raw_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let gate = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    ];
    let up = gate.clone();
    let down = vec![
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0, //
        1.0, 1.0, 1.0,
    ];
    (gate, up, down)
}

pub(crate) fn build_micro_expert(origin_id: u32, bits: (u8, u8, u8)) -> ExpertWeights {
    let (g, u, d) = micro_expert_raw_weights();
    ExpertWeights {
        origin_id,
        gate: Some(QuantWeightMatrix::encode_sym_int(&g, 3, 4, bits.0, 32).unwrap()),
        up: QuantWeightMatrix::encode_sym_int(&u, 3, 4, bits.1, 32).unwrap(),
        down: QuantWeightMatrix::encode_sym_int(&d, 4, 3, bits.2, 32).unwrap(),
    }
}

pub(crate) fn synthetic_vec(len: usize, seed: i32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as i32 * 31 + seed * 17 + 7) % 89) - 44) as f32 * 0.05_f32)
        .collect()
}

pub(crate) fn dense_matmul_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for tok in 0..m {
        for row in 0..n {
            let mut acc = 0.0_f64;
            for col in 0..k {
                acc += f64::from(x[tok * k + col]) * f64::from(w[row * k + col]);
            }
            out[tok * n + row] = acc as f32;
        }
    }
    out
}

pub(crate) fn map_one_expert(exp: ExpertWeights) -> BTreeMap<u32, ExpertWeights> {
    let mut map = BTreeMap::new();
    map.insert(exp.origin_id, exp);
    map
}
