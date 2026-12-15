#![allow(clippy::unwrap_used)]

use super::*;
use tensvode_core_dtype::DType;
use tensvode_model_ir::{
    ComposeFamilyId, DimExpr, MissingPolicy, NormStage, PosEncodingSpec, RegionKind, RegionSpec,
    RollbackStrategy, SemanticTag, StateKind, TV_COMPOSE_SCHEMA_V1, TokenSelector,
    WeightProvenance, sha256_hex,
};

fn hidden_port(dim: usize) -> PortSpec {
    PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(dim)],
        layout: "row_major".to_string(),
        device: "cpu".to_string(),
        semantic_tag: SemanticTag::Hidden,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::PostNorm,
        quant_scale: None,
    }
}

fn mk_weight(param_id: &str, seed: &[u8], tensor_key: &str, trainable: bool) -> WeightRef {
    WeightRef {
        param_id: param_id.to_string(),
        artifact_sha256: sha256_hex(seed),
        tensor_key: tensor_key.to_string(),
        slice_bounds: None,
        shard_axis: None,
        transpose: false,
        ggml_or_nf4_layout: "F32".to_string(),
        block_elems: 1,
        alias_group: None,
        provenance: WeightProvenance::Artifact,
        trainable,
    }
}

fn base_verified_graph() -> VerifiedGraph {
    let hp = hidden_port(16);
    let logit_p = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(32)],
        layout: "row_major".to_string(),
        device: "cpu".to_string(),
        semantic_tag: SemanticTag::Logits,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    let tok_p = PortSpec {
        dtype: DType::INT32,
        shape: vec![DimExpr::Static(16)],
        layout: "row_major".to_string(),
        device: "cpu".to_string(),
        semantic_tag: SemanticTag::TokenIds,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    let spec = GraphSpec {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        opset: 1,
        family: ComposeFamilyId::MicroSecHybrid,
        model_name: "txn-fixture".to_string(),
        hidden_dim: 16,
        vocab_size: 32,
        max_context_len: 1_048_576,
        inputs: BTreeMap::from([("token_ids".to_string(), tok_p)]),
        outputs: BTreeMap::from([("lm_logits".to_string(), logit_p.clone())]),
        nodes: vec![
            NodeSpec {
                stable_id: "embed".to_string(),
                op: "Embedding".to_string(),
                op_version: 1,
                region_id: "backbone".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::new(),
                inputs: vec!["token_ids".to_string()],
                outputs: vec!["h0".to_string()],
                output_ports: BTreeMap::from([("h0".to_string(), hp.clone())]),
                input_ports: BTreeMap::new(),
                params: vec!["embed.w".to_string()],
                effects: Vec::new(),
            },
            NodeSpec {
                stable_id: "ffn.0".to_string(),
                op: "SwiGluFfn".to_string(),
                op_version: 1,
                region_id: "backbone".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::from([("tag".to_string(), "orig".to_string())]),
                inputs: vec!["h0".to_string()],
                outputs: vec!["h1".to_string()],
                output_ports: BTreeMap::from([("h1".to_string(), hp.clone())]),
                input_ports: BTreeMap::from([("h0".to_string(), hp.clone())]),
                params: vec!["ffn.0.w".to_string()],
                effects: Vec::new(),
            },
            NodeSpec {
                stable_id: "lm_head".to_string(),
                op: "LmHead".to_string(),
                op_version: 1,
                region_id: "epilogue".to_string(),
                physical_layer: None,
                attrs: BTreeMap::new(),
                inputs: vec!["h1".to_string()],
                outputs: vec!["lm_logits".to_string()],
                output_ports: BTreeMap::from([("lm_logits".to_string(), logit_p)]),
                input_ports: BTreeMap::from([("h1".to_string(), hp)]),
                params: vec!["lm_head.w".to_string()],
                effects: vec!["read_only".to_string()],
            },
        ],
        regions: vec![
            RegionSpec {
                region_id: "backbone".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["embed".to_string(), "ffn.0".to_string()],
                state_ids: Vec::new(),
            },
            RegionSpec {
                region_id: "epilogue".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["lm_head".to_string()],
                state_ids: Vec::new(),
            },
        ],
        states: Vec::new(),
        weights: vec![
            mk_weight("embed.w", b"embed", "embed.weight", false),
            mk_weight("ffn.0.w", b"ffn0", "ffn.0.weight", true),
            mk_weight("lm_head.w", b"lm", "lm_head.weight", false),
        ],
        observers: Vec::new(),
        source_digests: BTreeMap::from([("base_content_sha256".to_string(), sha256_hex(b"b"))]),
    };
    VerifiedGraph::verify_and_seal(spec).unwrap()
}

#[test]
fn t_a3_01_pos() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let orig_spec = initial.spec().clone();
    let mut editor = TransactionalGraphEditor::new(initial);
    let hp = hidden_port(16);

    // Edit 1: insert RmsNorm node after `ffn.0` and rewire `lm_head`.
    let b1 = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-1-insert-norm".to_string(),
        ops: vec![TransactionalEditOp::AddNode {
            node: NodeSpec {
                stable_id: "norm.extra".to_string(),
                op: "RmsNorm".to_string(),
                op_version: 1,
                region_id: "backbone".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::new(),
                inputs: vec!["h1".to_string()],
                outputs: vec!["h1_norm".to_string()],
                output_ports: BTreeMap::from([("h1_norm".to_string(), hp.clone())]),
                input_ports: BTreeMap::from([("h1".to_string(), hp.clone())]),
                params: vec!["norm.extra.w".to_string()],
                effects: Vec::new(),
            },
            insert_index: Some(2),
            rewire_consumers: vec![ConsumerRewire {
                consumer_node_id: "lm_head".to_string(),
                old_input: "h1".to_string(),
                new_input: "h1_norm".to_string(),
            }],
            region_slots: vec![RegionMembershipSlot {
                region_id: "backbone".to_string(),
                node_pos: 2,
            }],
            new_weights: vec![IndexedWeightEntry {
                index: 2,
                weight: mk_weight("norm.extra.w", b"norm-extra", "norm.extra.weight", true),
            }],
            new_states: Vec::new(),
        }],
    };
    let r1 = editor.apply_batch(&b1).unwrap();
    assert!(!r1.replayed_idempotently);
    assert_ne!(r1.new_digest, orig_digest);

    // Idempotent replay with same operation_id + identical payload returns existing digest!
    let r1_replay = editor.apply_batch(&b1).unwrap();
    assert!(r1_replay.replayed_idempotently);
    assert_eq!(r1_replay.new_digest, r1.new_digest);

    // Edit 2: replace `ffn.0` with updated SwiGluFfn weight + attr.
    let mut repl = editor
        .current_graph()
        .spec()
        .nodes
        .iter()
        .find(|n| n.stable_id == "ffn.0")
        .unwrap()
        .clone();
    repl.attrs.insert("tag".to_string(), "v2".to_string());
    let b2 = TransactionalEditBatch {
        expected_parent_digest: r1.new_digest.clone(),
        operation_id: "op-2-replace-ffn".to_string(),
        ops: vec![TransactionalEditOp::ReplaceNode {
            target_node_id: "ffn.0".to_string(),
            expected_old_op: Some("SwiGluFfn".to_string()),
            replacement: repl,
            rewire_consumers: Vec::new(),
            upsert_weights: vec![IndexedWeightEntry {
                index: 1,
                weight: mk_weight("ffn.0.w", b"ffn0-v2", "ffn.0.weight.v2", true),
            }],
            remove_weight_ids: Vec::new(),
        }],
    };
    let r2 = editor.apply_batch(&b2).unwrap();
    assert_ne!(r2.new_digest, r1.new_digest);

    // Edit 3: attach observer + update node attr.
    let b3 = TransactionalEditBatch {
        expected_parent_digest: r2.new_digest.clone(),
        operation_id: "op-3-obs-attr".to_string(),
        ops: vec![
            TransactionalEditOp::AttachObserver {
                observer: ObserverSpec {
                    id: "obs.h1".to_string(),
                    site_selector: "layer.0.ffn.out".to_string(),
                    port: "h1".to_string(),
                    channels: Vec::new(),
                    token_selector: TokenSelector::LastValid,
                    dtype: DType::FP32,
                    retention: "step".to_string(),
                    max_single_bytes: 1024,
                    max_total_bytes: 4096,
                    on_missing: MissingPolicy::Error,
                },
                insert_index: None,
            },
            TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: "ffn.0".to_string(),
                expected_old_attrs: BTreeMap::from([("tag".to_string(), Some("v2".to_string()))]),
                set_attrs: BTreeMap::from([("tag".to_string(), "v3".to_string())]),
                remove_attrs: Vec::new(),
            },
        ],
    };
    let r3 = editor.apply_batch(&b3).unwrap();
    assert_ne!(r3.new_digest, r2.new_digest);

    // Reverse-order undo (3 -> 2 -> 1) MUST restore exact original canonical semantic digest!
    let u3 = editor.apply_inverse(&r3.inverse).unwrap();
    assert_eq!(u3.new_digest, r2.new_digest);
    let u2 = editor.apply_inverse(&r2.inverse).unwrap();
    assert_eq!(u2.new_digest, r1.new_digest);
    let u1 = editor.apply_inverse(&r1.inverse).unwrap();
    assert_eq!(u1.new_digest, orig_digest);
    assert_eq!(editor.current_graph().spec(), &orig_spec);
}

#[test]
fn t_a3_01_neg() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let orig_spec = initial.spec().clone();
    let mut editor = TransactionalGraphEditor::new(initial);

    // 1. Mid-batch failure leaves original graph, weights, and ledger untouched!
    let failing_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-mid-fail".to_string(),
        ops: vec![
            TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: "ffn.0".to_string(),
                expected_old_attrs: BTreeMap::new(),
                set_attrs: BTreeMap::from([("tag".to_string(), "mutated".to_string())]),
                remove_attrs: Vec::new(),
            },
            TransactionalEditOp::RewireConsumers {
                rewires: vec![ConsumerRewire {
                    consumer_node_id: "nonexistent_consumer".to_string(),
                    old_input: "h1".to_string(),
                    new_input: "h0".to_string(),
                }],
            },
        ],
    };
    assert_eq!(
        editor
            .apply_batch(&failing_batch)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::ValueUnknown)
    );
    assert_eq!(editor.current_digest(), orig_digest);
    assert_eq!(editor.current_graph().spec(), &orig_spec);
    assert_eq!(editor.idempotency_len(), 0);

    // 2. Final verify failure rolls back clone completely!
    let mut bad_node = orig_spec.nodes[1].clone();
    bad_node.op = "BogusUnregisteredOp".to_string();
    let bad_verify_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-bad-verify".to_string(),
        ops: vec![TransactionalEditOp::ReplaceNode {
            target_node_id: "ffn.0".to_string(),
            expected_old_op: Some("SwiGluFfn".to_string()),
            replacement: bad_node,
            rewire_consumers: Vec::new(),
            upsert_weights: Vec::new(),
            remove_weight_ids: Vec::new(),
        }],
    };
    assert_eq!(
        editor
            .apply_batch(&bad_verify_batch)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::PortSemantics)
    );
    assert_eq!(editor.current_digest(), orig_digest);
    assert_eq!(editor.idempotency_len(), 0);

    // 3. Same operation_id with DIFFERENT payload returns conflict error!
    let valid_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-idem-key".to_string(),
        ops: vec![TransactionalEditOp::UpdateNodeAttrs {
            target_node_id: "ffn.0".to_string(),
            expected_old_attrs: BTreeMap::new(),
            set_attrs: BTreeMap::from([("tag".to_string(), "v1".to_string())]),
            remove_attrs: Vec::new(),
        }],
    };
    let committed = editor.apply_batch(&valid_batch).unwrap();
    let conflicting_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest,
        operation_id: "op-idem-key".to_string(),
        ops: vec![TransactionalEditOp::UpdateNodeAttrs {
            target_node_id: "ffn.0".to_string(),
            expected_old_attrs: BTreeMap::new(),
            set_attrs: BTreeMap::from([("tag".to_string(), "different".to_string())]),
            remove_attrs: Vec::new(),
        }],
    };
    assert_eq!(
        editor
            .apply_batch(&conflicting_batch)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
    assert_eq!(editor.current_digest(), committed.new_digest);

    // 4. Stale expected_parent_digest rejected!
    let stale_batch = TransactionalEditBatch {
        expected_parent_digest: "0000_stale_digest".to_string(),
        operation_id: "op-stale".to_string(),
        ops: Vec::new(),
    };
    assert_eq!(
        editor.apply_batch(&stale_batch).unwrap_err().compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
}

#[test]
fn tv14_non_default_observer_budget_apply_undo_exact_parity() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let orig_spec = initial.spec().clone();
    let mut editor = TransactionalGraphEditor::new(initial);

    // 1. Attach observer with non-default budget 32_768 (instead of 65_536) + non-default metadata,
    //    plus node attribute `observer_budget = "32768"`.
    let non_default_obs = ObserverSpec {
        id: "obs.budget32k".to_string(),
        site_selector: "epilogue.post_mix_norm".to_string(),
        port: "h1".to_string(),
        channels: vec!["ch0".to_string(), "ch1".to_string()],
        token_selector: TokenSelector::Range { start: 0, end: 4 },
        dtype: DType::FP16,
        retention: "session".to_string(),
        max_single_bytes: 32_768,
        max_total_bytes: 65_536,
        on_missing: MissingPolicy::Skip,
    };
    let attach_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-obs-32k".to_string(),
        ops: vec![
            TransactionalEditOp::AttachObserver {
                observer: non_default_obs.clone(),
                insert_index: None,
            },
            TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: "ffn.0".to_string(),
                expected_old_attrs: BTreeMap::new(),
                set_attrs: BTreeMap::from([("observer_budget".to_string(), "32768".to_string())]),
                remove_attrs: Vec::new(),
            },
        ],
    };
    let r_attach = editor.apply_batch(&attach_batch).unwrap();
    assert_eq!(
        editor.current_graph().spec().observers[0].max_single_bytes,
        32_768
    );
    assert_eq!(
        editor.current_graph().spec().nodes[1]
            .attrs
            .get("observer_budget")
            .map(String::as_str),
        Some("32768")
    );

    // Verify independent undo from serialized edited_graph.json restores exact original digest!
    let edited_json = editor.current_graph().spec().to_canonical_json();
    let restored_independent =
        TransactionalGraphEditor::undo_edited_graph_json(&edited_json, &r_attach.inverse).unwrap();
    assert_eq!(restored_independent.semantic_digest(), orig_digest);
    assert_eq!(restored_independent.spec(), &orig_spec);

    // 2. Detach the non-default 32_768 observer, then undo the detach -> MUST preserve 32_768!
    let after_attach_digest = editor.current_digest().to_string();
    let detach_batch = TransactionalEditBatch {
        expected_parent_digest: after_attach_digest.clone(),
        operation_id: "op-detach-32k".to_string(),
        ops: vec![TransactionalEditOp::DetachObserver {
            observer_id: "obs.budget32k".to_string(),
        }],
    };
    let r_detach = editor.apply_batch(&detach_batch).unwrap();
    assert!(editor.current_graph().spec().observers.is_empty());

    let u_detach = editor.apply_inverse(&r_detach.inverse).unwrap();
    assert_eq!(u_detach.new_digest, after_attach_digest);
    assert_eq!(editor.current_graph().spec().observers[0], non_default_obs);
    assert_eq!(
        editor.current_graph().spec().observers[0].max_single_bytes,
        32_768
    );

    // 3. Undo the original attach -> exact original digest parity!
    let u_attach = editor.apply_inverse(&r_attach.inverse).unwrap();
    assert_eq!(u_attach.new_digest, orig_digest);
    assert_eq!(editor.current_graph().spec(), &orig_spec);

    // 4. Same op_id with observer budget 65_536 vs 32_768 has DIFFERENT payload digest & is rejected!
    let mut default_obs = non_default_obs;
    default_obs.max_single_bytes = 65_536;
    let conflict_obs_batch = TransactionalEditBatch {
        expected_parent_digest: orig_digest,
        operation_id: "op-obs-32k".to_string(),
        ops: vec![
            TransactionalEditOp::AttachObserver {
                observer: default_obs,
                insert_index: None,
            },
            TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: "ffn.0".to_string(),
                expected_old_attrs: BTreeMap::new(),
                set_attrs: BTreeMap::from([("observer_budget".to_string(), "32768".to_string())]),
                remove_attrs: Vec::new(),
            },
        ],
    };
    assert_ne!(
        attach_batch.payload_digest(),
        conflict_obs_batch.payload_digest()
    );
    assert_eq!(
        editor
            .apply_batch(&conflict_obs_batch)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
}

#[test]
fn tv14_three_step_sequential_edit_and_reverse_undo_exact_parity() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let orig_spec = initial.spec().clone();
    let mut editor = TransactionalGraphEditor::new(initial);
    let hp = hidden_port(16);

    // Step 1: Attach non-default observer (budget = 32_768) + set attr `observer_budget = 32768`.
    let s1 = editor
        .apply_batch(&TransactionalEditBatch {
            expected_parent_digest: orig_digest.clone(),
            operation_id: "seq-1".to_string(),
            ops: vec![
                TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id: "obs.seq1".to_string(),
                        site_selector: "layer.0.ffn.out".to_string(),
                        port: "h1".to_string(),
                        channels: vec!["c0".to_string()],
                        token_selector: TokenSelector::MeanPool,
                        dtype: DType::FP32,
                        retention: "step".to_string(),
                        max_single_bytes: 32_768,
                        max_total_bytes: 131_072,
                        on_missing: MissingPolicy::Error,
                    },
                    insert_index: None,
                },
                TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: "ffn.0".to_string(),
                    expected_old_attrs: BTreeMap::from([(
                        "tag".to_string(),
                        Some("orig".to_string()),
                    )]),
                    set_attrs: BTreeMap::from([
                        ("observer_budget".to_string(), "32768".to_string()),
                        ("tag".to_string(), "step1".to_string()),
                    ]),
                    remove_attrs: Vec::new(),
                },
            ],
        })
        .unwrap();

    // Step 2: Replace `ffn.0` changing `physical_layer` from Some(0) -> Some(1) and updating weight.
    let mut repl = editor
        .current_graph()
        .spec()
        .nodes
        .iter()
        .find(|n| n.stable_id == "ffn.0")
        .unwrap()
        .clone();
    repl.physical_layer = Some(1);
    repl.attrs
        .insert("custom_flag".to_string(), "enabled".to_string());
    let s2 = editor
        .apply_batch(&TransactionalEditBatch {
            expected_parent_digest: s1.new_digest.clone(),
            operation_id: "seq-2".to_string(),
            ops: vec![TransactionalEditOp::ReplaceNode {
                target_node_id: "ffn.0".to_string(),
                expected_old_op: Some("SwiGluFfn".to_string()),
                replacement: repl,
                rewire_consumers: Vec::new(),
                upsert_weights: vec![IndexedWeightEntry {
                    index: 1,
                    weight: mk_weight("ffn.0.w", b"ffn-s2", "ffn.0.w.s2", true),
                }],
                remove_weight_ids: Vec::new(),
            }],
        })
        .unwrap();

    // Step 3: Insert RmsNorm with non-default attrs and rewire `lm_head`.
    let s3 = editor
        .apply_batch(&TransactionalEditBatch {
            expected_parent_digest: s2.new_digest.clone(),
            operation_id: "seq-3".to_string(),
            ops: vec![TransactionalEditOp::AddNode {
                node: NodeSpec {
                    stable_id: "norm.seq3".to_string(),
                    op: "RmsNorm".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(1),
                    attrs: BTreeMap::from([("eps".to_string(), "1e-6".to_string())]),
                    inputs: vec!["h1".to_string()],
                    outputs: vec!["h1_s3".to_string()],
                    output_ports: BTreeMap::from([("h1_s3".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h1".to_string(), hp)]),
                    params: vec!["norm.s3.w".to_string()],
                    effects: Vec::new(),
                },
                insert_index: Some(2),
                rewire_consumers: vec![ConsumerRewire {
                    consumer_node_id: "lm_head".to_string(),
                    old_input: "h1".to_string(),
                    new_input: "h1_s3".to_string(),
                }],
                region_slots: vec![RegionMembershipSlot {
                    region_id: "backbone".to_string(),
                    node_pos: 2,
                }],
                new_weights: vec![IndexedWeightEntry {
                    index: 2,
                    weight: mk_weight("norm.s3.w", b"ns3", "norm.s3.weight", false),
                }],
                new_states: Vec::new(),
            }],
        })
        .unwrap();

    // Reverse-order undo (3 -> 2 -> 1) restores every exact intermediate & final digest!
    let u3 = editor.apply_inverse(&s3.inverse).unwrap();
    assert_eq!(u3.new_digest, s2.new_digest);
    // Replaying exact same inverse is safely idempotent!
    let u3_replay = editor.apply_inverse(&s3.inverse).unwrap();
    assert!(u3_replay.replayed_idempotently);
    assert_eq!(u3_replay.new_digest, s2.new_digest);

    let u2 = editor.apply_inverse(&s2.inverse).unwrap();
    assert_eq!(u2.new_digest, s1.new_digest);
    assert_eq!(
        editor.current_graph().spec().nodes[1].physical_layer,
        Some(0)
    );

    let u1 = editor.apply_inverse(&s1.inverse).unwrap();
    assert_eq!(u1.new_digest, orig_digest);
    assert_eq!(editor.current_graph().spec(), &orig_spec);
}

#[test]
fn tv14_same_op_id_replace_node_physical_layer_and_all_semantic_fields_rejected() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let base_ffn = initial.spec().nodes[1].clone();

    let mk_replace_batch = |replacement: NodeSpec| TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-replace-physical-layer".to_string(),
        ops: vec![TransactionalEditOp::ReplaceNode {
            target_node_id: "ffn.0".to_string(),
            expected_old_op: Some("SwiGluFfn".to_string()),
            replacement,
            rewire_consumers: Vec::new(),
            upsert_weights: Vec::new(),
            remove_weight_ids: Vec::new(),
        }],
    };

    // Counterexample 2: ReplaceNode with physical_layer = Some(1) vs Some(0) with SAME op_id!
    let mut repl_layer1 = base_ffn.clone();
    repl_layer1.physical_layer = Some(1);
    let mut repl_layer0 = base_ffn.clone();
    repl_layer0.physical_layer = Some(0);
    let mut repl_none = base_ffn.clone();
    repl_none.physical_layer = None;

    let batch_l1 = mk_replace_batch(repl_layer1);
    let batch_l0 = mk_replace_batch(repl_layer0);
    let batch_none = mk_replace_batch(repl_none);

    assert_ne!(
        batch_l1.payload_digest(),
        batch_l0.payload_digest(),
        "ReplaceNode physical_layer 1 vs 0 MUST produce distinct payload digests"
    );
    assert_ne!(batch_l1.payload_digest(), batch_none.payload_digest());
    assert_ne!(batch_l0.payload_digest(), batch_none.payload_digest());

    // Submit independently -> confirm different graph digests.
    let mut e1 = TransactionalGraphEditor::new(initial.clone());
    let mut e0 = TransactionalGraphEditor::new(initial.clone());
    let r1 = e1.apply_batch(&batch_l1).unwrap();
    let r0 = e0.apply_batch(&batch_l0).unwrap();
    assert_ne!(r1.new_digest, r0.new_digest);

    // Replaying SAME op_id with physical_layer = 0 on editor that committed physical_layer = 1
    // MUST be rejected with StaleSnapshot conflict (NEVER treated as idempotent replay!).
    let err = e1.apply_batch(&batch_l0).unwrap_err();
    assert_eq!(err.compose_code(), Some(ComposeErrorCode::StaleSnapshot));
    assert_eq!(e1.current_digest(), r1.new_digest);
    assert_eq!(e1.current_graph().spec().nodes[1].physical_layer, Some(1));

    // Exact replay of batch_l1 still succeeds idempotently!
    let replay = e1.apply_batch(&batch_l1).unwrap();
    assert!(replay.replayed_idempotently);
    assert_eq!(replay.new_digest, r1.new_digest);

    // Verify EVERY semantic field of NodeSpec alters ReplaceNode AND AddNode payload_digest!
    let base_replace_digest = batch_l0.payload_digest();
    let mut mutated_nodes: Vec<(&str, NodeSpec)> = Vec::new();
    let mut n = base_ffn.clone();
    n.op_version = 2;
    mutated_nodes.push(("op_version", n));
    let mut n = base_ffn.clone();
    n.region_id = "epilogue".to_string();
    mutated_nodes.push(("region_id", n));
    let mut n = base_ffn.clone();
    n.physical_layer = Some(7);
    mutated_nodes.push(("physical_layer", n));
    let mut n = base_ffn.clone();
    n.inputs = vec!["h0_alt".to_string()];
    mutated_nodes.push(("inputs", n));
    let mut n = base_ffn.clone();
    n.outputs = vec!["h1_alt".to_string()];
    mutated_nodes.push(("outputs", n));
    let mut n = base_ffn.clone();
    n.input_ports.get_mut("h0").unwrap().dtype = DType::FP16;
    mutated_nodes.push(("input_ports.dtype", n));
    let mut n = base_ffn.clone();
    n.output_ports.get_mut("h1").unwrap().shape = vec![DimExpr::Static(32)];
    mutated_nodes.push(("output_ports.shape", n));
    let mut n = base_ffn.clone();
    n.params = vec!["ffn.alt.w".to_string()];
    mutated_nodes.push(("params", n));
    let mut n = base_ffn.clone();
    n.effects = vec!["read_only".to_string()];
    mutated_nodes.push(("effects", n));
    let mut n = base_ffn.clone();
    n.attrs
        .insert("observer_budget".to_string(), "32768".to_string());
    mutated_nodes.push(("attrs", n));

    let base_add = TransactionalEditBatch {
        expected_parent_digest: orig_digest.clone(),
        operation_id: "op-add-check".to_string(),
        ops: vec![TransactionalEditOp::AddNode {
            node: base_ffn,
            insert_index: Some(1),
            rewire_consumers: Vec::new(),
            region_slots: vec![RegionMembershipSlot {
                region_id: "backbone".to_string(),
                node_pos: 1,
            }],
            new_weights: vec![IndexedWeightEntry {
                index: 0,
                weight: mk_weight("w0", b"w0", "w0.k", false),
            }],
            new_states: vec![IndexedStateEntry {
                index: 0,
                state: StateSpec {
                    state_id: "s0".to_string(),
                    kind: StateKind::FullKv,
                    slot_index: 0,
                    readers: vec!["ffn.0".to_string()],
                    writers: vec!["ffn.0".to_string()],
                    rollback_strategy: RollbackStrategy::SnapshotRestore,
                },
            }],
        }],
    };
    let base_add_digest = base_add.payload_digest();

    for (field_name, mut_node) in mutated_nodes {
        assert_ne!(
            mk_replace_batch(mut_node.clone()).payload_digest(),
            base_replace_digest,
            "ReplaceNode payload_digest must commit to NodeSpec.{field_name}"
        );
        let mut alt_add = base_add.clone();
        if let TransactionalEditOp::AddNode { ref mut node, .. } = alt_add.ops[0] {
            *node = mut_node;
        }
        assert_ne!(
            alt_add.payload_digest(),
            base_add_digest,
            "AddNode payload_digest must commit to NodeSpec.{field_name}"
        );
    }

    // Weight & state slot indices must also be committed into payload_digest!
    let mut alt_w_idx = base_add.clone();
    if let TransactionalEditOp::AddNode {
        ref mut new_weights,
        ..
    } = alt_w_idx.ops[0]
    {
        new_weights[0].index = 2;
    }
    assert_ne!(alt_w_idx.payload_digest(), base_add_digest);

    let mut alt_s_idx = base_add;
    if let TransactionalEditOp::AddNode {
        ref mut new_states, ..
    } = alt_s_idx.ops[0]
    {
        new_states[0].index = 3;
    }
    assert_ne!(alt_s_idx.payload_digest(), base_add_digest);
}

#[test]
fn tv14_corrupted_empty_edited_graph_or_tampered_inverse_fails_undo_without_corrupting_state() {
    let initial = base_verified_graph();
    let orig_digest = initial.semantic_digest().to_string();
    let mut editor = TransactionalGraphEditor::new(initial);

    let r1 = editor
        .apply_batch(&TransactionalEditBatch {
            expected_parent_digest: orig_digest,
            operation_id: "op-edit-1".to_string(),
            ops: vec![TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: "ffn.0".to_string(),
                expected_old_attrs: BTreeMap::from([("tag".to_string(), Some("orig".to_string()))]),
                set_attrs: BTreeMap::from([("observer_budget".to_string(), "32768".to_string())]),
                remove_attrs: Vec::new(),
            }],
        })
        .unwrap();
    let pre_undo_digest = editor.current_digest().to_string();
    let pre_undo_spec = editor.current_graph().spec().clone();
    let pre_undo_ledger_len = editor.idempotency_len();

    // 1. Empty edited graph (0 nodes) rejected cleanly!
    let mut empty_spec = pre_undo_spec.clone();
    empty_spec.nodes.clear();
    assert!(matches!(
        TransactionalGraphEditor::undo_edited_graph(&empty_spec, &r1.inverse),
        Err(CoreError::ArtifactCorrupted(_))
    ));

    // 2. Empty or malformed JSON edited graph rejected cleanly!
    assert!(matches!(
        TransactionalGraphEditor::undo_edited_graph_json("", &r1.inverse),
        Err(CoreError::ArtifactCorrupted(_))
    ));
    assert!(TransactionalGraphEditor::undo_edited_graph_json("{corrupted", &r1.inverse).is_err());

    // 3. Corrupted / drifted edited graph (altered attribute changing digest) rejected cleanly!
    let mut drifted_spec = pre_undo_spec.clone();
    drifted_spec.nodes[1]
        .attrs
        .insert("tampered".to_string(), "yes".to_string());
    assert_eq!(
        TransactionalGraphEditor::undo_edited_graph(&drifted_spec, &r1.inverse)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );

    // 4. Tampered inverse_digest rejected without corrupting pre-undo editor state!
    let mut bad_digest_inv = r1.inverse.clone();
    bad_digest_inv.inverse_digest = sha256_hex(b"tampered-inverse-digest");
    assert_eq!(
        editor
            .apply_inverse(&bad_digest_inv)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );
    assert_eq!(editor.current_digest(), pre_undo_digest);
    assert_eq!(editor.current_graph().spec(), &pre_undo_spec);
    assert_eq!(editor.idempotency_len(), pre_undo_ledger_len);

    // 5. Tampered undo op (even if attacker recomputes inverse_digest!) rejected BOTH by ledger
    //    check on same editor AND by post-undo parent_digest_before check on fresh editor,
    //    leaving pre-undo state 100% intact!
    let mut forged_inv = r1.inverse.clone();
    forged_inv.undo_batch.ops.clear();
    forged_inv.inverse_digest = forged_inv.compute_digest();

    // On original editor (caught by ledger parity check):
    assert_eq!(
        editor
            .apply_inverse(&forged_inv)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );
    assert_eq!(editor.current_digest(), pre_undo_digest);
    assert_eq!(editor.current_graph().spec(), &pre_undo_spec);
    assert_eq!(editor.idempotency_len(), pre_undo_ledger_len);

    // On fresh editor without forward ledger entry (caught by post-undo restored digest check!):
    let mut fresh_editor = TransactionalGraphEditor::new(editor.current_graph().clone());
    assert_eq!(
        fresh_editor
            .apply_inverse(&forged_inv)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
    assert_eq!(fresh_editor.current_digest(), pre_undo_digest);
    assert_eq!(fresh_editor.current_graph().spec(), &pre_undo_spec);
    assert_eq!(fresh_editor.idempotency_len(), 0);
}
