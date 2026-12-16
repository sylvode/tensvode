//! Unit tests for `tensvode-quant-ir` covering Q07 positive/negative gates,
//! Q17 standalone closure, D08 5-dimensional port rejection, >2^53 integer safety,
//! host path rejection, DeepSeek-V4.1 dual-namespace normalization, and LoRA isolation.

#![allow(clippy::unwrap_used)]

use crate::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

fn sample_param_key(node: &str, role: ParamRole, origin: ExpertOrigin) -> ParamKey {
    ParamKey {
        source_model_rev:
            "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522"
                .to_string(),
        source_content_sha256: Digest::hash_domain("src", node.as_bytes()),
        logical_node_id: node.to_string(),
        layer_idx: Some(14),
        role,
        expert_origin: origin,
        row_range: Some(SliceRange::new(0, 2304).unwrap()),
        col_range: Some(SliceRange::new(0, 5120).unwrap()),
        alias_group: None,
    }
}

fn sample_transform() -> TransformDescriptor {
    TransformDescriptor::new(
        128,
        (1_u64 << 53) + 7_777,
        Digest::hash_domain("signs", b"l14-e7"),
        RotationOrder::SignsThenHadamardV1,
        Some(Digest::hash_domain("awq", b"l14-e7")),
        true,
    )
    .unwrap()
}

fn sample_correction(coord_domain: Digest) -> CorrectionDescriptor {
    CorrectionDescriptor::new(
        Digest::hash_domain("prefix", b"l14-e7-w1"),
        16,
        coord_domain,
        Digest::hash_domain("corr_a", b"l14-e7-w1"),
        Digest::hash_domain("corr_b", b"l14-e7-w1"),
    )
    .unwrap()
}

fn sample_spec() -> QuantSpec {
    let transform = sample_transform();
    let correction = sample_correction(transform.transform_id);
    QuantSpec {
        format_id: "tv.ds_ih4_swar_v1".to_string(),
        domain: QuantDomain::Weight,
        group_size: 128,
        bits_x100: 150,
        transform: Some(transform),
        correction: Some(correction),
        residual_stages: 1,
        codebook_digest: None,
    }
}

fn sample_draft() -> DraftDescriptor {
    DraftDescriptor {
        family: "ds41_dspark".to_string(),
        target_layers: vec![37, 38, 39],
        block_size: 5,
        noise_token_id: 128_799,
        vocab_size: 129_280,
        tied_embed_alias: true,
    }
}

fn sample_port() -> QuantPortSpec {
    QuantPortSpec {
        dtype: DType::BF16,
        shape: vec![1, 64, 5120],
        domain: QuantDomain::Activation,
        device: "metal:0".to_string(),
        layout_id: "row_major".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct BigIntHolder {
    #[serde(with = "crate::u64_as_dec_string")]
    seed_u64: u64,
    #[serde(with = "crate::i64_as_dec_string")]
    mult_i64: i64,
}

#[test]
fn t_q07_pos() {
    // 1. All 7 canonical digest types are deterministic, distinct, and refresh on field mutation.
    let pk1 = sample_param_key(
        "layers.14.ffn.experts.7.w1",
        ParamRole::MoeGate,
        ExpertOrigin::Routed(7),
    );
    pk1.validate().unwrap();
    let d_param = pk1.digest();
    let mut pk1_mut = pk1.clone();
    pk1_mut.expert_origin = ExpertOrigin::Routed(91);
    assert_ne!(d_param, pk1_mut.digest());

    let tf = sample_transform();
    tf.validate().unwrap();
    let d_transform = tf.digest();
    assert_eq!(d_transform, tf.transform_id);
    let tf_alt = TransformDescriptor::new(
        128,
        tf.sign_seed,
        tf.sign_digest,
        RotationOrder::HadamardThenSignsV1,
        tf.paired_scale_digest,
        tf.scale_folded,
    )
    .unwrap();
    assert_ne!(d_transform, tf_alt.digest());

    let corr = sample_correction(tf.transform_id);
    corr.validate().unwrap();
    corr.validate_against_parent(corr.parent_prefix_digest, tf.transform_id)
        .unwrap();
    let d_corr = corr.digest();
    let mut corr_mut = corr.clone();
    corr_mut.rank = 32;
    assert_ne!(d_corr, corr_mut.digest());

    let spec = sample_spec();
    spec.validate().unwrap();
    let d_spec = spec.digest();
    let mut spec_mut = spec.clone();
    spec_mut.bits_x100 = 200;
    assert_ne!(d_spec, spec_mut.digest());

    let variant = Variant::new(
        pk1.clone(),
        spec.clone(),
        true,
        Some(Digest::hash_domain("parent_var", b"r1")),
        Digest::hash_domain("payload", b"l14-e7-w1-bytes"),
        2_211_840,
    )
    .unwrap();
    let d_variant = variant.digest();
    assert_eq!(d_variant, variant.variant_id);
    let variant_mut = Variant::new(
        pk1.clone(),
        spec.clone(),
        false,
        variant.parent_variant_id,
        variant.payload_digest,
        variant.byte_len,
    )
    .unwrap();
    assert_ne!(d_variant, variant_mut.digest());

    let mut table = QuantBindingTable::new(Digest::hash_domain("graph", b"ds41"));
    table.draft = Some(sample_draft());
    table.excluded_branches = vec!["vision".to_string()];
    table.required_capabilities = vec![
        "tv.ds41.text.v1".to_string(),
        "tv.ds_ih4_swar.v1".to_string(),
    ];
    table
        .insert_binding(
            "layers.14.ffn.experts.7.w1".to_string(),
            Binding {
                param_key: pk1,
                variant_id: variant.variant_id,
                spec,
                residency: ResidencyKind::Resident,
            },
        )
        .unwrap();
    table.validate().unwrap();
    let d_binding = table.binding_id();
    let d_place_resident = table.placement_digest();

    // DS.4 separation: residency switch leaves logical binding_id unchanged while updating placement_digest.
    let mut table_ssd = table.clone();
    table_ssd
        .bindings
        .get_mut("layers.14.ffn.experts.7.w1")
        .unwrap()
        .residency = ResidencyKind::SsdExpertStream;
    assert_eq!(table_ssd.binding_id(), d_binding);
    assert_ne!(table_ssd.placement_digest(), d_place_resident);

    // Capability mutation changes binding_id deterministically.
    let mut table_mut = table.clone();
    table_mut
        .required_capabilities
        .push("tv.engram.pages.v1".to_string());
    assert_ne!(table_mut.binding_id(), d_binding);

    let snap = PinnedQuantSnapshot::new(
        1,
        "tenant-prod",
        table.graph_id,
        d_binding,
        Digest::hash_domain("plan", b"metal-m5"),
    )
    .unwrap();
    let d_snapshot = snap.digest();
    assert_eq!(d_snapshot, snap.snapshot_id);
    let snap_gen2 =
        PinnedQuantSnapshot::new(2, "tenant-prod", table.graph_id, d_binding, snap.plan_id)
            .unwrap();
    assert_ne!(d_snapshot, snap_gen2.digest());

    let seven_digests: BTreeSet<Digest> = [
        d_param,
        d_transform,
        d_corr,
        d_spec,
        d_variant,
        d_binding,
        d_snapshot,
    ]
    .into_iter()
    .collect();
    assert_eq!(seven_digests.len(), 7);

    // 2. > 2^53 integer canonical decimal string serialization & JSON round-trip.
    let tf_json = serde_json::to_string(&tf).unwrap();
    assert!(tf_json.contains("\"sign_seed\":\"9007199254748769\""));
    assert!(tf_json.contains("\"order\":\"signs_then_hadamard.v1\""));
    let tf_back: TransformDescriptor = serde_json::from_str(&tf_json).unwrap();
    assert_eq!(tf_back, tf);

    let big = BigIntHolder {
        seed_u64: u64::MAX,
        mult_i64: -((1_i64 << 53) + 42),
    };
    let big_json = serde_json::to_string(&big).unwrap();
    assert!(big_json.contains("\"seed_u64\":\"18446744073709551615\""));
    assert!(big_json.contains("\"mult_i64\":\"-9007199254741034\""));
    let big_back: BigIntHolder = serde_json::from_str(&big_json).unwrap();
    assert_eq!(big_back, big);

    // Engram 64-bit odd multiplier safe encoding helper.
    let engram_mult: i64 = 76_632_096_046_245;
    assert_eq!(
        decode_i64_json_safe(&encode_i64_json_safe(engram_mult)).unwrap(),
        engram_mult
    );
    let over_u64 = MAX_SAFE_JSON_U64 + 99;
    let encoded_u64 = encode_u64_json_safe(over_u64);
    assert!(encoded_u64.is_string());
    assert_eq!(decode_u64_json_safe(&encoded_u64).unwrap(), over_u64);
    let over_i64 = MIN_SAFE_JSON_I64 - 99;
    let encoded_i64 = encode_i64_json_safe(over_i64);
    assert!(encoded_i64.is_string());
    assert_eq!(decode_i64_json_safe(&encoded_i64).unwrap(), over_i64);

    // 3. DeepSeek-V4.1 dual-namespace normalization.
    assert_eq!(
        normalize_ds41_tensor_name("model.layers.14.self_attn.wq_a.weight_scale_inv").unwrap(),
        Some("layers.14.attn.wq_a.scale".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("layers.14.attn.wq_a.scale").unwrap(),
        Some("layers.14.attn.wq_a.scale".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("model.layers.14.mlp.experts.7.w1.weight_scale_inv").unwrap(),
        Some("layers.14.ffn.experts.7.w1.scale".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("model.layers.14.mlp.gate.e_score_correction_bias").unwrap(),
        Some("layers.14.ffn.gate.bias".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("model.vision.blocks.3.mlp.w1.weight").unwrap(),
        Some("vision.blocks.3.mlp.w1.weight".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("mtp.0.embed.weight").unwrap(),
        None
    );
    assert_eq!(
        normalize_ds41_tensor_name("model.mtp.2.head.weight").unwrap(),
        None
    );
    assert_eq!(
        normalize_ds41_tensor_name("mtp.2.markov_head.embed.weight").unwrap(),
        Some("mtp.2.markov_head.embed.weight".to_string())
    );
    assert_eq!(
        normalize_ds41_tensor_name("mtp.2.markov_head.head.weight").unwrap(),
        Some("mtp.2.markov_head.head.weight".to_string())
    );

    // 4. Compatible port check & lowering transition classifications (Reuse, Repack, Bridge).
    let p = sample_port();
    p.validate().unwrap();
    p.check_quant_compatible(&p).unwrap();
    assert_eq!(classify_port_transition(&p, &p), Conversion::Reuse);

    let mut p_rot = p.clone();
    p_rot.hadamard_domain = Some(tf.transform_id);
    assert!(matches!(
        classify_port_transition(&p, &p_rot),
        Conversion::Bridge {
            op: OpId::RotationForwardV1,
            ..
        }
    ));
    assert!(matches!(
        classify_port_transition(&p_rot, &p),
        Conversion::Bridge {
            op: OpId::RotationInverseV1,
            ..
        }
    ));

    let mut p_a8 = p.clone();
    p_a8.dtype = DType::FP8E4M3;
    p_a8.activation_protocol = ActivationQuantProtocol::A8Hadamard {
        block_size: 128,
        transform_id: tf.transform_id,
    };
    p_a8.hadamard_domain = Some(tf.transform_id);
    assert!(matches!(
        classify_port_transition(&p, &p_a8),
        Conversion::Bridge {
            op: OpId::ActivationQuantizeV1,
            ..
        }
    ));

    let w_legacy = QuantPortSpec {
        dtype: DType::INT8,
        shape: vec![256, 256],
        domain: QuantDomain::Weight,
        device: "cpu:0".to_string(),
        layout_id: "legacy.tv_q6k_linear_v0".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    };
    let mut w_ggml = w_legacy.clone();
    w_ggml.layout_id = "ggml.q6_k_v1".to_string();
    assert!(matches!(
        classify_port_transition(&w_legacy, &w_ggml),
        Conversion::Repack {
            repack_op: OpId::LayoutRepackV1,
            ..
        }
    ));

    // Table JSON round-trip preserves binding_id bit-for-bit.
    let table_json = serde_json::to_string(&table).unwrap();
    let table_back: QuantBindingTable = serde_json::from_str(&table_json).unwrap();
    table_back.validate().unwrap();
    assert_eq!(table_back.binding_id(), d_binding);
}

#[test]
fn t_q07_neg() {
    // 1. D08 5-dimensional port rejection (+ domain/dtype/shape) MUST return DomainMismatch (exit 54).
    let base = sample_port();
    let mut diff_device = base.clone();
    diff_device.device = "cuda:0".to_string();
    let mut diff_layout = base.clone();
    diff_layout.layout_id = "tiled_16k".to_string();
    let mut diff_act = base.clone();
    diff_act.activation_protocol = ActivationQuantProtocol::Fp8E4M3G32Ue8m0;
    let mut diff_scale = base.clone();
    diff_scale.unfolded_paired_scale = Some(Digest::hash_domain("scale", b"s0"));
    let mut diff_had = base.clone();
    diff_had.hadamard_domain = Some(Digest::hash_domain("had", b"h0"));
    let mut diff_domain = base.clone();
    diff_domain.domain = QuantDomain::KvCache;
    let mut diff_shape = base.clone();
    diff_shape.shape = vec![1, 64, 4096];

    for bad_port in [
        diff_device,
        diff_layout,
        diff_act,
        diff_scale,
        diff_had.clone(),
        diff_domain.clone(),
        diff_shape,
    ] {
        let err = base.check_quant_compatible(&bad_port).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err.cli_exit_code(), 54);
    }

    // Cross-domain & direct Hadamard-A -> Hadamard-B transitions reject with DomainMismatch (54).
    assert!(matches!(
        classify_port_transition(&base, &diff_domain),
        Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            ..
        }
    ));
    let mut diff_had2 = base.clone();
    diff_had2.hadamard_domain = Some(Digest::hash_domain("had", b"h1"));
    assert!(matches!(
        classify_port_transition(&diff_had, &diff_had2),
        Conversion::Reject {
            code: QuantErrorCode::DomainMismatch,
            ..
        }
    ));

    // Lossy format transition (FP32 scale Q40 -> FP16 scale Q40) rejects with LossyNotAuthorized (59).
    let w_f32s = QuantPortSpec {
        dtype: DType::INT8,
        shape: vec![32, 32],
        domain: QuantDomain::Weight,
        device: "cpu:0".to_string(),
        layout_id: "legacy.tv_q40_f32s_v0".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    };
    let mut w_q40 = w_f32s.clone();
    w_q40.layout_id = "ggml.q4_0_v1".to_string();
    assert!(matches!(
        classify_port_transition(&w_f32s, &w_q40),
        Conversion::Reject {
            code: QuantErrorCode::LossyNotAuthorized,
            ..
        }
    ));

    // 2. Host path and traversal rejection (ClosureIncomplete, exit 58).
    for bad_path in [
        "/Users/alice/models/ds41",
        "C:\\Users\\alice\\ds41",
        "D:/weights/ds41",
        "file:///tmp/ds41",
        "../parent/secret",
        "layers/../escape",
        "~/models/ds41",
    ] {
        let mut bad_pk =
            sample_param_key("layers.0.attn.wq_a", ParamRole::AttnQ, ExpertOrigin::None);
        bad_pk.source_model_rev = bad_path.to_string();
        let err = bad_pk.validate().unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
        assert_eq!(err.cli_exit_code(), 58);

        let norm_err = normalize_ds41_tensor_name(bad_path).unwrap_err();
        assert_eq!(
            norm_err.quant_code(),
            Some(QuantErrorCode::ClosureIncomplete)
        );
    }

    // 3. Invalid half-open SliceRange (start >= end -> BlockGeometry, exit 52).
    for (s, e) in [(10, 10), (11, 10)] {
        let err = SliceRange::new(s, e).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err.cli_exit_code(), 52);
    }

    // 4. CorrectionDescriptor MUST reject business LoRA conflation with DomainMismatch (exit 54).
    let bad_corr = CorrectionDescriptor {
        parent_prefix_digest: Digest::hash_domain("prefix", b"p0"),
        rank: 8,
        coord_domain_digest: Digest::hash_domain("coord", b"c0"),
        a_digest: Digest::hash_domain("a", b"a0"),
        b_digest: Digest::hash_domain("b", b"b0"),
        is_business_lora: true,
    };
    let corr_err = bad_corr.validate().unwrap_err();
    assert_eq!(corr_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(corr_err.cli_exit_code(), 54);

    // 5. Missing RotationOrder tag MUST fail deserialization (never guess!).
    let missing_order_json = format!(
        "{{\"transform_id\":\"{}\",\"block_size\":128,\"sign_seed\":\"42\",\"sign_digest\":\"{}\",\"paired_scale_digest\":null,\"scale_folded\":false}}",
        Digest::hash_domain("t", b"1"),
        Digest::hash_domain("s", b"1"),
    );
    assert!(serde_json::from_str::<TransformDescriptor>(&missing_order_json).is_err());
    let parse_err = RotationOrder::parse("").unwrap_err();
    assert_eq!(parse_err.quant_code(), Some(QuantErrorCode::UnknownFormat));

    // 6. Raw JSON integers > 2^53-1 MUST fail deserialization to prevent IEEE-754 truncation.
    let unsafe_raw_u64 = r#"{"seed_u64":9007199254740993,"mult_i64":"1"}"#;
    assert!(serde_json::from_str::<BigIntHolder>(unsafe_raw_u64).is_err());
    let unsafe_raw_i64 = r#"{"seed_u64":"1","mult_i64":-9007199254740993}"#;
    assert!(serde_json::from_str::<BigIntHolder>(unsafe_raw_i64).is_err());
    let unsafe_val = serde_json::json!(MAX_SAFE_JSON_U64 + 1);
    assert!(decode_u64_json_safe(&unsafe_val).is_err());

    // 7. Duplicate/conflicting bindings & domain hygiene violations in QuantBindingTable.
    let pk_a = sample_param_key(
        "layers.14.ffn.experts.7.w1",
        ParamRole::MoeGate,
        ExpertOrigin::Routed(7),
    );
    let mut pk_overlap = pk_a.clone();
    pk_overlap.row_range = Some(SliceRange::new(1024, 2304).unwrap());
    let spec = sample_spec();
    let var_id = Digest::hash_domain("v", b"1");
    let mut table = QuantBindingTable::new(Digest::hash_domain("g", b"1"));
    table.bindings.insert(
        "k1".to_string(),
        Binding {
            param_key: pk_a,
            variant_id: var_id,
            spec: spec.clone(),
            residency: ResidencyKind::Resident,
        },
    );
    table.bindings.insert(
        "k2".to_string(),
        Binding {
            param_key: pk_overlap,
            variant_id: var_id,
            spec: spec.clone(),
            residency: ResidencyKind::Resident,
        },
    );
    let overlap_err = table.validate().unwrap_err();
    assert_eq!(
        overlap_err.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    // Duplicate JSON keys rejected by custom deserializer.
    let mut single = QuantBindingTable::new(Digest::hash_domain("g", b"1"));
    single
        .insert_binding(
            "dup".to_string(),
            Binding {
                param_key: sample_param_key(
                    "layers.0.attn.wq_a",
                    ParamRole::AttnQ,
                    ExpertOrigin::None,
                ),
                variant_id: var_id,
                spec: spec.clone(),
                residency: ResidencyKind::Resident,
            },
        )
        .unwrap();
    let binding_json = serde_json::to_string(&single.bindings["dup"]).unwrap();
    let dup_table_json = format!(
        "{{\"graph_id\":\"{}\",\"bindings\":{{\"dup\":{},\"dup\":{}}},\"draft\":null,\"excluded_branches\":[],\"required_capabilities\":[]}}",
        single.graph_id, binding_json, binding_json
    );
    assert!(serde_json::from_str::<QuantBindingTable>(&dup_table_json).is_err());

    // Domain hygiene: EngramTable under Weight domain rejected with exit 54.
    let mut bad_domain_table = QuantBindingTable::new(Digest::hash_domain("g", b"1"));
    let err = bad_domain_table
        .insert_binding(
            "layers.1.engram.embed".to_string(),
            Binding {
                param_key: sample_param_key(
                    "layers.1.engram.embed",
                    ParamRole::EngramTable,
                    ExpertOrigin::None,
                ),
                variant_id: var_id,
                spec,
                residency: ResidencyKind::SsdPaged,
            },
        )
        .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err.cli_exit_code(), 54);
}

#[test]
fn t_q17_closure_and_non_overlapping_slices() {
    let mut pk_top = sample_param_key(
        "layers.14.ffn.experts.7.w1",
        ParamRole::MoeGate,
        ExpertOrigin::Routed(7),
    );
    pk_top.row_range = Some(SliceRange::new(0, 1152).unwrap());
    let mut pk_bot = pk_top.clone();
    pk_bot.row_range = Some(SliceRange::new(1152, 2304).unwrap());

    let spec = sample_spec();
    let v_top = Digest::hash_domain("v", b"top");
    let v_bot = Digest::hash_domain("v", b"bot");
    let mut table = QuantBindingTable::new(Digest::hash_domain("g", b"tp2"));
    table
        .insert_binding(
            "l14.e7.w1.top".to_string(),
            Binding {
                param_key: pk_top,
                variant_id: v_top,
                spec: spec.clone(),
                residency: ResidencyKind::Resident,
            },
        )
        .unwrap();
    table
        .insert_binding(
            "l14.e7.w1.bot".to_string(),
            Binding {
                param_key: pk_bot,
                variant_id: v_bot,
                spec,
                residency: ResidencyKind::Resident,
            },
        )
        .unwrap();
    table.validate().unwrap();

    let all_available = table.required_artifact_digests();
    table.verify_closure(&all_available).unwrap();

    let mut incomplete = all_available;
    let dropped = incomplete.iter().next().copied().unwrap();
    incomplete.remove(&dropped);
    let err = table.verify_closure(&incomplete).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
    assert_eq!(err.cli_exit_code(), 58);
}
