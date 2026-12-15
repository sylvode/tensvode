//! Transactional batch graph edits (`TransactionalEditBatch`), consumer rewiring,
//! idempotency ledger, atomic clone-and-verify commit, and exact inverse generation (`A3.01`).

use std::collections::BTreeMap;

use tensvode_core_config::DocValue;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{
    GraphSpec, NodeSpec, ObserverSpec, PortSpec, StateSpec, VerifiedGraph, WeightRef,
    canonical_doc_sha256,
};

/// Single directed consumer input edge rewiring instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsumerRewire {
    pub consumer_node_id: String,
    pub old_input: String,
    pub new_input: String,
}

impl ConsumerRewire {
    #[must_use]
    pub fn inverted(&self) -> Self {
        Self {
            consumer_node_id: self.consumer_node_id.clone(),
            old_input: self.new_input.clone(),
            new_input: self.old_input.clone(),
        }
    }

    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "consumer_node_id".to_string(),
            DocValue::Str(self.consumer_node_id.clone()),
        );
        m.insert("new_input".to_string(), DocValue::Str(self.new_input.clone()));
        m.insert("old_input".to_string(), DocValue::Str(self.old_input.clone()));
        DocValue::Table(m)
    }
}

/// Exact region membership position preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionMembershipSlot {
    pub region_id: String,
    pub node_pos: usize,
}

/// Exact weight slot preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedWeightEntry {
    pub index: usize,
    pub weight: WeightRef,
}

/// Exact state slot preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedStateEntry {
    pub index: usize,
    pub state: StateSpec,
}

/// Atomic graph mutation operation inside [`TransactionalEditBatch`] (`A3.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransactionalEditOp {
    AddNode {
        node: NodeSpec,
        insert_index: Option<usize>,
        rewire_consumers: Vec<ConsumerRewire>,
        region_slots: Vec<RegionMembershipSlot>,
        new_weights: Vec<IndexedWeightEntry>,
        new_states: Vec<IndexedStateEntry>,
    },
    ReplaceNode {
        target_node_id: String,
        expected_old_op: Option<String>,
        replacement: NodeSpec,
        rewire_consumers: Vec<ConsumerRewire>,
        upsert_weights: Vec<IndexedWeightEntry>,
        remove_weight_ids: Vec<String>,
    },
    RemoveNode {
        target_node_id: String,
        expected_old_op: Option<String>,
        rewire_consumers: Vec<ConsumerRewire>,
        remove_weight_ids: Vec<String>,
        remove_state_ids: Vec<String>,
    },
    RewireConsumers {
        rewires: Vec<ConsumerRewire>,
    },
    AttachObserver {
        observer: ObserverSpec,
        insert_index: Option<usize>,
    },
    DetachObserver {
        observer_id: String,
    },
    UpdateNodeAttrs {
        target_node_id: String,
        expected_old_attrs: BTreeMap<String, Option<String>>,
        set_attrs: BTreeMap<String, String>,
        remove_attrs: Vec<String>,
    },
    SetOutputs {
        add_outputs: BTreeMap<String, PortSpec>,
        remove_outputs: Vec<String>,
    },
}

impl TransactionalEditOp {
    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        match self {
            Self::AddNode {
                node,
                insert_index,
                rewire_consumers,
                region_slots,
                new_weights,
                new_states,
            } => {
                m.insert("kind".to_string(), DocValue::Str("AddNode".to_string()));
                m.insert("node_id".to_string(), DocValue::Str(node.stable_id.clone()));
                m.insert("op".to_string(), DocValue::Str(node.op.clone()));
                m.insert("op_version".to_string(), DocValue::Int(i64::from(node.op_version)));
                m.insert(
                    "inputs".to_string(),
                    DocValue::Array(node.inputs.iter().cloned().map(DocValue::Str).collect()),
                );
                m.insert(
                    "outputs".to_string(),
                    DocValue::Array(node.outputs.iter().cloned().map(DocValue::Str).collect()),
                );
                m.insert(
                    "params".to_string(),
                    DocValue::Array(node.params.iter().cloned().map(DocValue::Str).collect()),
                );
                m.insert(
                    "effects".to_string(),
                    DocValue::Array(node.effects.iter().cloned().map(DocValue::Str).collect()),
                );
                if let Some(idx) = insert_index {
                    m.insert("insert_index".to_string(), DocValue::Int(*idx as i64));
                }
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(rewire_consumers.iter().map(ConsumerRewire::to_doc).collect()),
                );
                m.insert(
                    "region_slots".to_string(),
                    DocValue::Array(
                        region_slots
                            .iter()
                            .map(|r| DocValue::Str(format!("{}:{}", r.region_id, r.node_pos)))
                            .collect(),
                    ),
                );
                m.insert(
                    "weights".to_string(),
                    DocValue::Array(new_weights.iter().map(|w| w.weight.to_doc()).collect()),
                );
                m.insert(
                    "states".to_string(),
                    DocValue::Array(new_states.iter().map(|s| s.state.to_doc()).collect()),
                );
            }
            Self::ReplaceNode {
                target_node_id,
                expected_old_op,
                replacement,
                rewire_consumers,
                upsert_weights,
                remove_weight_ids,
            } => {
                m.insert("kind".to_string(), DocValue::Str("ReplaceNode".to_string()));
                m.insert(
                    "target_node_id".to_string(),
                    DocValue::Str(target_node_id.clone()),
                );
                if let Some(old_op) = expected_old_op {
                    m.insert("expected_old_op".to_string(), DocValue::Str(old_op.clone()));
                }
                m.insert(
                    "replacement_id".to_string(),
                    DocValue::Str(replacement.stable_id.clone()),
                );
                m.insert(
                    "replacement_op".to_string(),
                    DocValue::Str(replacement.op.clone()),
                );
                m.insert(
                    "replacement_attrs".to_string(),
                    DocValue::Table(
                        replacement
                            .attrs
                            .iter()
                            .map(|(k, v)| (k.clone(), DocValue::Str(v.clone())))
                            .collect(),
                    ),
                );
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(rewire_consumers.iter().map(ConsumerRewire::to_doc).collect()),
                );
                m.insert(
                    "upsert_weights".to_string(),
                    DocValue::Array(upsert_weights.iter().map(|w| w.weight.to_doc()).collect()),
                );
                m.insert(
                    "remove_weight_ids".to_string(),
                    DocValue::Array(remove_weight_ids.iter().cloned().map(DocValue::Str).collect()),
                );
            }
            Self::RemoveNode {
                target_node_id,
                expected_old_op,
                rewire_consumers,
                remove_weight_ids,
                remove_state_ids,
            } => {
                m.insert("kind".to_string(), DocValue::Str("RemoveNode".to_string()));
                m.insert(
                    "target_node_id".to_string(),
                    DocValue::Str(target_node_id.clone()),
                );
                if let Some(old_op) = expected_old_op {
                    m.insert("expected_old_op".to_string(), DocValue::Str(old_op.clone()));
                }
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(rewire_consumers.iter().map(ConsumerRewire::to_doc).collect()),
                );
                m.insert(
                    "remove_weight_ids".to_string(),
                    DocValue::Array(remove_weight_ids.iter().cloned().map(DocValue::Str).collect()),
                );
                m.insert(
                    "remove_state_ids".to_string(),
                    DocValue::Array(remove_state_ids.iter().cloned().map(DocValue::Str).collect()),
                );
            }
            Self::RewireConsumers { rewires } => {
                m.insert(
                    "kind".to_string(),
                    DocValue::Str("RewireConsumers".to_string()),
                );
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(rewires.iter().map(ConsumerRewire::to_doc).collect()),
                );
            }
            Self::AttachObserver {
                observer,
                insert_index,
            } => {
                m.insert(
                    "kind".to_string(),
                    DocValue::Str("AttachObserver".to_string()),
                );
                m.insert("observer".to_string(), observer.to_doc());
                if let Some(idx) = insert_index {
                    m.insert("insert_index".to_string(), DocValue::Int(*idx as i64));
                }
            }
            Self::DetachObserver { observer_id } => {
                m.insert(
                    "kind".to_string(),
                    DocValue::Str("DetachObserver".to_string()),
                );
                m.insert("observer_id".to_string(), DocValue::Str(observer_id.clone()));
            }
            Self::UpdateNodeAttrs {
                target_node_id,
                expected_old_attrs,
                set_attrs,
                remove_attrs,
            } => {
                m.insert(
                    "kind".to_string(),
                    DocValue::Str("UpdateNodeAttrs".to_string()),
                );
                m.insert(
                    "target_node_id".to_string(),
                    DocValue::Str(target_node_id.clone()),
                );
                m.insert(
                    "expected_old_attrs".to_string(),
                    DocValue::Table(
                        expected_old_attrs
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.clone(),
                                    v.as_ref().map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
                                )
                            })
                            .collect(),
                    ),
                );
                m.insert(
                    "set_attrs".to_string(),
                    DocValue::Table(
                        set_attrs
                            .iter()
                            .map(|(k, v)| (k.clone(), DocValue::Str(v.clone())))
                            .collect(),
                    ),
                );
                m.insert(
                    "remove_attrs".to_string(),
                    DocValue::Array(remove_attrs.iter().cloned().map(DocValue::Str).collect()),
                );
            }
            Self::SetOutputs {
                add_outputs,
                remove_outputs,
            } => {
                m.insert("kind".to_string(), DocValue::Str("SetOutputs".to_string()));
                m.insert(
                    "add_outputs".to_string(),
                    DocValue::Table(
                        add_outputs
                            .iter()
                            .map(|(k, v)| (k.clone(), v.to_doc()))
                            .collect(),
                    ),
                );
                m.insert(
                    "remove_outputs".to_string(),
                    DocValue::Array(remove_outputs.iter().cloned().map(DocValue::Str).collect()),
                );
            }
        }
        DocValue::Table(m)
    }
}

/// Atomic batch of graph edits bound to `expected_parent_digest` and an idempotency `operation_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransactionalEditBatch {
    pub expected_parent_digest: String,
    pub operation_id: String,
    pub ops: Vec<TransactionalEditOp>,
}

impl TransactionalEditBatch {
    /// Computes canonical SHA-256 over the full batch payload (excluding nothing semantic)
    /// for idempotency conflict detection.
    #[must_use]
    pub fn payload_digest(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "expected_parent_digest".to_string(),
            DocValue::Str(self.expected_parent_digest.clone()),
        );
        m.insert(
            "ops".to_string(),
            DocValue::Array(self.ops.iter().map(TransactionalEditOp::to_doc).collect()),
        );
        canonical_doc_sha256(&DocValue::Table(m))
    }
}

/// Exact structured inverse batch emitted on successful commit so reverse-order undo restores
/// the exact original canonical semantic digest (`A3.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InverseEditBatch {
    pub original_operation_id: String,
    pub parent_digest_before: String,
    pub result_digest_after: String,
    pub undo_batch: TransactionalEditBatch,
}

/// Stored idempotency ledger entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdempotencyEntry {
    pub operation_id: String,
    pub payload_digest: String,
    pub parent_digest: String,
    pub result_digest: String,
    pub inverse: InverseEditBatch,
}

/// Receipt returned by [`TransactionalGraphEditor::apply_batch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditTxnReceipt {
    pub operation_id: String,
    pub parent_digest: String,
    pub new_digest: String,
    pub replayed_idempotently: bool,
    pub inverse: InverseEditBatch,
}

/// Authoritative transactional graph editor maintaining an immutable [`VerifiedGraph`] and
/// an idempotency ledger (`A3.01`).
#[derive(Clone, Debug)]
pub struct TransactionalGraphEditor {
    current: VerifiedGraph,
    idempotency_ledger: BTreeMap<String, IdempotencyEntry>,
}

impl TransactionalGraphEditor {
    /// Creates a new transactional editor anchored at `initial`.
    #[must_use]
    pub fn new(initial: VerifiedGraph) -> Self {
        Self {
            current: initial,
            idempotency_ledger: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn current_graph(&self) -> &VerifiedGraph {
        &self.current
    }

    #[must_use]
    pub fn current_digest(&self) -> &str {
        self.current.semantic_digest()
    }

    #[must_use]
    pub fn idempotency_len(&self) -> usize {
        self.idempotency_ledger.len()
    }

    #[must_use]
    pub fn idempotency_entry(&self, operation_id: &str) -> Option<&IdempotencyEntry> {
        self.idempotency_ledger.get(operation_id)
    }

    /// Atomically applies `batch` on a private clone of `current`, verifying every precondition,
    /// rewiring all specified consumers, running full [`VerifiedGraph::verify_and_seal`], and
    /// emitting an exact [`InverseEditBatch`].
    ///
    /// On ANY error, `current` (graph, weights, states, observers) and `idempotency_ledger` are
    /// completely untouched.
    pub fn apply_batch(&mut self, batch: &TransactionalEditBatch) -> CoreResult<EditTxnReceipt> {
        if batch.operation_id.trim().is_empty() {
            return Err(CoreError::Config("TransactionalEditBatch.operation_id cannot be empty"));
        }
        let payload_digest = batch.payload_digest();

        // 1. Check idempotency ledger BEFORE checking parent digest (allows safe replay after commit!).
        if let Some(existing) = self.idempotency_ledger.get(&batch.operation_id) {
            if existing.payload_digest == payload_digest {
                return Ok(EditTxnReceipt {
                    operation_id: existing.operation_id.clone(),
                    parent_digest: existing.parent_digest.clone(),
                    new_digest: existing.result_digest.clone(),
                    replayed_idempotently: true,
                    inverse: existing.inverse.clone(),
                });
            }
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                self.current.semantic_digest(),
                Some(batch.operation_id.clone()),
                Some("operation_id".to_string()),
                existing.payload_digest.clone(),
                payload_digest,
                "operation_id was already committed with a different payload; use a fresh operation_id",
            )));
        }

        // 2. Enforce exact parent digest CAS precondition.
        let parent_digest = self.current.semantic_digest().to_string();
        if batch.expected_parent_digest != parent_digest {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &parent_digest,
                Some(batch.operation_id.clone()),
                Some("expected_parent_digest".to_string()),
                &parent_digest,
                &batch.expected_parent_digest,
                "re-read current graph semantic digest before submitting edit batch",
            )));
        }

        // 3. Apply all ops onto a private clone while recording exact inverse ops.
        let mut working = self.current.spec().clone();
        let mut inverse_ops_forward_order: Vec<TransactionalEditOp> =
            Vec::with_capacity(batch.ops.len());

        for op in &batch.ops {
            let inv = apply_single_op_on_clone(&mut working, op, &parent_digest)?;
            inverse_ops_forward_order.push(inv);
        }

        // 4. Full authoritative graph verification before committing anything!
        let sealed = VerifiedGraph::verify_and_seal(working)?;
        let new_digest = sealed.semantic_digest().to_string();

        inverse_ops_forward_order.reverse();
        let inverse = InverseEditBatch {
            original_operation_id: batch.operation_id.clone(),
            parent_digest_before: parent_digest.clone(),
            result_digest_after: new_digest.clone(),
            undo_batch: TransactionalEditBatch {
                expected_parent_digest: new_digest.clone(),
                operation_id: format!("undo:{}", batch.operation_id),
                ops: inverse_ops_forward_order,
            },
        };

        // 5. Atomic commit: swap verified graph and record idempotency entry.
        self.current = sealed;
        self.idempotency_ledger.insert(
            batch.operation_id.clone(),
            IdempotencyEntry {
                operation_id: batch.operation_id.clone(),
                payload_digest,
                parent_digest: parent_digest.clone(),
                result_digest: new_digest.clone(),
                inverse: inverse.clone(),
            },
        );

        Ok(EditTxnReceipt {
            operation_id: batch.operation_id.clone(),
            parent_digest,
            new_digest,
            replayed_idempotently: false,
            inverse,
        })
    }

    /// Applies an emitted [`InverseEditBatch`] transactionally to undo a prior edit.
    pub fn apply_inverse(&mut self, inverse: &InverseEditBatch) -> CoreResult<EditTxnReceipt> {
        self.apply_batch(&inverse.undo_batch)
    }
}

fn apply_rewires(
    spec: &mut GraphSpec,
    rewires: &[ConsumerRewire],
    graph_digest: &str,
) -> CoreResult<Vec<ConsumerRewire>> {
    let mut inverted = Vec::with_capacity(rewires.len());
    for rw in rewires {
        let Some(consumer) = spec
            .nodes
            .iter_mut()
            .find(|n| n.stable_id == rw.consumer_node_id)
        else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                graph_digest,
                Some(rw.consumer_node_id.clone()),
                Some(rw.old_input.clone()),
                "existing consumer node stable_id",
                format!("missing consumer `{}`", rw.consumer_node_id),
                "specify existing downstream consumer nodes to rewire",
            )));
        };
        let mut matched = false;
        for inp in &mut consumer.inputs {
            if *inp == rw.old_input {
                *inp = rw.new_input.clone();
                matched = true;
            }
        }
        if !matched {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                graph_digest,
                Some(rw.consumer_node_id.clone()),
                Some(rw.old_input.clone()),
                format!("consumer input `{}`", rw.old_input),
                format!("inputs {:?}", consumer.inputs),
                "rewire only edges currently consumed by the specified consumer node",
            )));
        }
        if let Some(port) = consumer.input_ports.remove(&rw.old_input) {
            consumer.input_ports.insert(rw.new_input.clone(), port);
        }
        inverted.push(rw.inverted());
    }
    inverted.reverse();
    Ok(inverted)
}

fn apply_single_op_on_clone(
    spec: &mut GraphSpec,
    op: &TransactionalEditOp,
    graph_digest: &str,
) -> CoreResult<TransactionalEditOp> {
    match op {
        TransactionalEditOp::AddNode {
            node,
            insert_index,
            rewire_consumers,
            region_slots,
            new_weights,
            new_states,
        } => {
            if spec.nodes.iter().any(|n| n.stable_id == node.stable_id) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    graph_digest,
                    Some(node.stable_id.clone()),
                    None,
                    "unique node stable_id",
                    &node.stable_id,
                    "cannot add node whose stable_id already exists",
                )));
            }
            let idx = insert_index.unwrap_or(spec.nodes.len());
            if idx > spec.nodes.len() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    Some(node.stable_id.clone()),
                    Some("insert_index".to_string()),
                    format!("<= {}", spec.nodes.len()),
                    idx.to_string(),
                    "provide insert_index within graph node bounds",
                )));
            }
            spec.nodes.insert(idx, node.clone());

            // Insert weights at requested positions (sorted ascending so indices remain accurate).
            let mut sorted_w = new_weights.clone();
            sorted_w.sort_by_key(|w| w.index);
            let mut added_w_ids = Vec::with_capacity(sorted_w.len());
            for entry in sorted_w {
                let pos = entry.index.min(spec.weights.len());
                added_w_ids.push(entry.weight.param_id.clone());
                spec.weights.insert(pos, entry.weight);
            }

            // Insert states at requested positions.
            let mut sorted_s = new_states.clone();
            sorted_s.sort_by_key(|s| s.index);
            let mut added_s_ids = Vec::with_capacity(sorted_s.len());
            for entry in sorted_s {
                let pos = entry.index.min(spec.states.len());
                added_s_ids.push(entry.state.state_id.clone());
                spec.states.insert(pos, entry.state);
            }

            // Attach node into declared region slots.
            for slot in region_slots {
                if let Some(reg) = spec
                    .regions
                    .iter_mut()
                    .find(|r| r.region_id == slot.region_id)
                {
                    let pos = slot.node_pos.min(reg.node_ids.len());
                    reg.node_ids.insert(pos, node.stable_id.clone());
                    for sid in &added_s_ids {
                        if !reg.state_ids.contains(sid) {
                            reg.state_ids.push(sid.clone());
                        }
                    }
                }
            }

            let inv_rewires = apply_rewires(spec, rewire_consumers, graph_digest)?;

            Ok(TransactionalEditOp::RemoveNode {
                target_node_id: node.stable_id.clone(),
                expected_old_op: Some(node.op.clone()),
                rewire_consumers: inv_rewires,
                remove_weight_ids: added_w_ids,
                remove_state_ids: added_s_ids,
            })
        }
        TransactionalEditOp::ReplaceNode {
            target_node_id,
            expected_old_op,
            replacement,
            rewire_consumers,
            upsert_weights,
            remove_weight_ids,
        } => {
            let Some(pos) = spec
                .nodes
                .iter()
                .position(|n| n.stable_id == *target_node_id)
            else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    Some(target_node_id.clone()),
                    None,
                    "existing node stable_id",
                    target_node_id,
                    "replace requires an existing target_node_id",
                )));
            };
            let old_node = spec.nodes[pos].clone();
            if let Some(exp_op) = expected_old_op {
                if old_node.op != *exp_op {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        graph_digest,
                        Some(target_node_id.clone()),
                        Some("expected_old_op".to_string()),
                        exp_op,
                        &old_node.op,
                        "node operator precondition mismatch",
                    )));
                }
            }
            if replacement.stable_id != *target_node_id
                && spec.nodes.iter().any(|n| n.stable_id == replacement.stable_id)
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    graph_digest,
                    Some(replacement.stable_id.clone()),
                    None,
                    "unique replacement stable_id",
                    &replacement.stable_id,
                    "replacement stable_id collides with an existing node",
                )));
            }

            spec.nodes[pos] = replacement.clone();
            // Keep region node_ids synchronized if stable_id changed.
            if replacement.stable_id != *target_node_id {
                for reg in &mut spec.regions {
                    for nid in &mut reg.node_ids {
                        if nid == target_node_id {
                            *nid = replacement.stable_id.clone();
                        }
                    }
                }
            }

            // Record exact old weight state for bit-exact inverse.
            let mut inv_upsert_weights: Vec<IndexedWeightEntry> = Vec::new();
            let mut inv_remove_weight_ids: Vec<String> = Vec::new();

            for rm_id in remove_weight_ids {
                if let Some(w_idx) = spec.weights.iter().position(|w| w.param_id == *rm_id) {
                    let removed = spec.weights.remove(w_idx);
                    inv_upsert_weights.push(IndexedWeightEntry {
                        index: w_idx,
                        weight: removed,
                    });
                }
            }
            for entry in upsert_weights {
                if let Some(w_idx) = spec
                    .weights
                    .iter()
                    .position(|w| w.param_id == entry.weight.param_id)
                {
                    let prev = spec.weights[w_idx].clone();
                    inv_upsert_weights.push(IndexedWeightEntry {
                        index: w_idx,
                        weight: prev,
                    });
                    spec.weights[w_idx] = entry.weight.clone();
                } else {
                    let insert_pos = entry.index.min(spec.weights.len());
                    inv_remove_weight_ids.push(entry.weight.param_id.clone());
                    spec.weights.insert(insert_pos, entry.weight.clone());
                }
            }

            let inv_rewires = apply_rewires(spec, rewire_consumers, graph_digest)?;

            Ok(TransactionalEditOp::ReplaceNode {
                target_node_id: replacement.stable_id.clone(),
                expected_old_op: Some(replacement.op.clone()),
                replacement: old_node,
                rewire_consumers: inv_rewires,
                upsert_weights: inv_upsert_weights,
                remove_weight_ids: inv_remove_weight_ids,
            })
        }
        TransactionalEditOp::RemoveNode {
            target_node_id,
            expected_old_op,
            rewire_consumers,
            remove_weight_ids,
            remove_state_ids,
        } => {
            let Some(pos) = spec
                .nodes
                .iter()
                .position(|n| n.stable_id == *target_node_id)
            else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    Some(target_node_id.clone()),
                    None,
                    "existing node stable_id",
                    target_node_id,
                    "remove requires an existing target_node_id",
                )));
            };
            let old_node = spec.nodes[pos].clone();
            if let Some(exp_op) = expected_old_op {
                if old_node.op != *exp_op {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        graph_digest,
                        Some(target_node_id.clone()),
                        Some("expected_old_op".to_string()),
                        exp_op,
                        &old_node.op,
                        "node operator precondition mismatch on remove",
                    )));
                }
            }

            let inv_rewires = apply_rewires(spec, rewire_consumers, graph_digest)?;
            spec.nodes.remove(pos);

            let mut removed_region_slots = Vec::new();
            for reg in &mut spec.regions {
                if let Some(rpos) = reg.node_ids.iter().position(|id| id == target_node_id) {
                    reg.node_ids.remove(rpos);
                    removed_region_slots.push(RegionMembershipSlot {
                        region_id: reg.region_id.clone(),
                        node_pos: rpos,
                    });
                }
                reg.state_ids
                    .retain(|sid| !remove_state_ids.iter().any(|rm| rm == sid));
            }

            let mut removed_weights = Vec::new();
            for (idx, w) in spec.weights.iter().enumerate() {
                if remove_weight_ids.iter().any(|rm| rm == &w.param_id) {
                    removed_weights.push(IndexedWeightEntry {
                        index: idx,
                        weight: w.clone(),
                    });
                }
            }
            spec.weights
                .retain(|w| !remove_weight_ids.iter().any(|rm| rm == &w.param_id));

            let mut removed_states = Vec::new();
            for (idx, s) in spec.states.iter().enumerate() {
                if remove_state_ids.iter().any(|rm| rm == &s.state_id) {
                    removed_states.push(IndexedStateEntry {
                        index: idx,
                        state: s.clone(),
                    });
                }
            }
            spec.states
                .retain(|s| !remove_state_ids.iter().any(|rm| rm == &s.state_id));

            Ok(TransactionalEditOp::AddNode {
                node: old_node,
                insert_index: Some(pos),
                rewire_consumers: inv_rewires,
                region_slots: removed_region_slots,
                new_weights: removed_weights,
                new_states: removed_states,
            })
        }
        TransactionalEditOp::RewireConsumers { rewires } => {
            let inv = apply_rewires(spec, rewires, graph_digest)?;
            Ok(TransactionalEditOp::RewireConsumers { rewires: inv })
        }
        TransactionalEditOp::AttachObserver {
            observer,
            insert_index,
        } => {
            if spec.observers.iter().any(|o| o.id == observer.id) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    Some(observer.id.clone()),
                    Some("observer_id".to_string()),
                    "unique observer id",
                    &observer.id,
                    "cannot attach duplicate observer id",
                )));
            }
            let pos = insert_index.unwrap_or(spec.observers.len()).min(spec.observers.len());
            spec.observers.insert(pos, observer.clone());
            Ok(TransactionalEditOp::DetachObserver {
                observer_id: observer.id.clone(),
            })
        }
        TransactionalEditOp::DetachObserver { observer_id } => {
            let Some(pos) = spec.observers.iter().position(|o| o.id == *observer_id) else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    Some(observer_id.clone()),
                    Some("observer_id".to_string()),
                    "existing observer id",
                    observer_id,
                    "cannot detach non-existent observer",
                )));
            };
            let removed = spec.observers.remove(pos);
            Ok(TransactionalEditOp::AttachObserver {
                observer: removed,
                insert_index: Some(pos),
            })
        }
        TransactionalEditOp::UpdateNodeAttrs {
            target_node_id,
            expected_old_attrs,
            set_attrs,
            remove_attrs,
        } => {
            let Some(node) = spec
                .nodes
                .iter_mut()
                .find(|n| n.stable_id == *target_node_id)
            else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    Some(target_node_id.clone()),
                    None,
                    "existing node stable_id",
                    target_node_id,
                    "UpdateNodeAttrs requires an existing target_node_id",
                )));
            };
            for (k, exp) in expected_old_attrs {
                let actual = node.attrs.get(k);
                if actual != exp.as_ref() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StaleSnapshot,
                        graph_digest,
                        Some(target_node_id.clone()),
                        Some(k.clone()),
                        format!("{exp:?}"),
                        format!("{actual:?}"),
                        "node attribute precondition mismatch",
                    )));
                }
            }
            let mut inv_set = BTreeMap::new();
            let mut inv_remove = Vec::new();
            for (k, v) in set_attrs {
                match node.attrs.insert(k.clone(), v.clone()) {
                    Some(prev) => {
                        inv_set.insert(k.clone(), prev);
                    }
                    None => inv_remove.push(k.clone()),
                }
            }
            for k in remove_attrs {
                if let Some(prev) = node.attrs.remove(k) {
                    inv_set.insert(k.clone(), prev);
                }
            }
            Ok(TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: target_node_id.clone(),
                expected_old_attrs: BTreeMap::new(),
                set_attrs: inv_set,
                remove_attrs: inv_remove,
            })
        }
        TransactionalEditOp::SetOutputs {
            add_outputs,
            remove_outputs,
        } => {
            let mut inv_add = BTreeMap::new();
            let mut inv_remove = Vec::new();
            for rm in remove_outputs {
                let Some(old_port) = spec.outputs.remove(rm) else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        graph_digest,
                        None,
                        Some(rm.clone()),
                        "existing graph output to remove",
                        rm,
                        "only remove declared graph outputs",
                    )));
                };
                inv_add.insert(rm.clone(), old_port);
            }
            for (k, port) in add_outputs {
                match spec.outputs.insert(k.clone(), port.clone()) {
                    Some(prev) => {
                        inv_add.insert(k.clone(), prev);
                    }
                    None => inv_remove.push(k.clone()),
                }
            }
            Ok(TransactionalEditOp::SetOutputs {
                add_outputs: inv_add,
                remove_outputs: inv_remove,
            })
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::DType;
    use tensvode_model_ir::{
        ComposeFamilyId, DimExpr, MissingPolicy, NormStage, PosEncodingSpec, RegionKind,
        RegionSpec, SemanticTag, TV_COMPOSE_SCHEMA_V1, TokenSelector, WeightProvenance, sha256_hex,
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
                WeightRef {
                    param_id: "embed.w".to_string(),
                    artifact_sha256: sha256_hex(b"embed"),
                    tensor_key: "embed.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
                WeightRef {
                    param_id: "ffn.0.w".to_string(),
                    artifact_sha256: sha256_hex(b"ffn0"),
                    tensor_key: "ffn.0.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: true,
                },
                WeightRef {
                    param_id: "lm_head.w".to_string(),
                    artifact_sha256: sha256_hex(b"lm"),
                    tensor_key: "lm_head.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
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
                    weight: WeightRef {
                        param_id: "norm.extra.w".to_string(),
                        artifact_sha256: sha256_hex(b"norm-extra"),
                        tensor_key: "norm.extra.weight".to_string(),
                        slice_bounds: None,
                        shard_axis: None,
                        transpose: false,
                        ggml_or_nf4_layout: "F32".to_string(),
                        block_elems: 1,
                        alias_group: None,
                        provenance: WeightProvenance::Artifact,
                        trainable: true,
                    },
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
                    weight: WeightRef {
                        param_id: "ffn.0.w".to_string(),
                        artifact_sha256: sha256_hex(b"ffn0-v2"),
                        tensor_key: "ffn.0.weight.v2".to_string(),
                        slice_bounds: None,
                        shard_axis: None,
                        transpose: false,
                        ggml_or_nf4_layout: "F32".to_string(),
                        block_elems: 1,
                        alias_group: None,
                        provenance: WeightProvenance::Artifact,
                        trainable: true,
                    },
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

        // 1. Mid-batch failure: op 1 succeeds on clone, op 2 fails (missing consumer / invalid op) ->
        //    original graph, weights, and idempotency ledger MUST remain 100% untouched!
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
            editor.apply_batch(&failing_batch).unwrap_err().compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
        assert_eq!(editor.current_digest(), orig_digest);
        assert_eq!(editor.current_graph().spec(), &orig_spec);
        assert_eq!(editor.idempotency_len(), 0);

        // 2. Final verify failure (unregistered op inserted in batch) rolls back clone completely!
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
}
