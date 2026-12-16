//! Transactional batch graph edits (`TransactionalEditBatch`), consumer rewiring,
//! idempotency ledger, atomic clone-and-verify commit, and exact inverse generation (`A3.01`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{
    GraphSpec, MissingPolicy, NodeSpec, ObserverSpec, PortSpec, RegionKind, RegionSpec,
    RollbackStrategy, StateKind, StateSpec, TokenSelector, VerifiedGraph, WeightRef,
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
        m.insert(
            "new_input".to_string(),
            DocValue::Str(self.new_input.clone()),
        );
        m.insert(
            "old_input".to_string(),
            DocValue::Str(self.old_input.clone()),
        );
        DocValue::Table(m)
    }
}

/// Exact region membership position preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionMembershipSlot {
    pub region_id: String,
    pub node_pos: usize,
}

impl RegionMembershipSlot {
    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("node_pos".to_string(), DocValue::Int(self.node_pos as i64));
        m.insert(
            "region_id".to_string(),
            DocValue::Str(self.region_id.clone()),
        );
        DocValue::Table(m)
    }
}

/// Exact weight slot preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedWeightEntry {
    pub index: usize,
    pub weight: WeightRef,
}

impl IndexedWeightEntry {
    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("index".to_string(), DocValue::Int(self.index as i64));
        m.insert("weight".to_string(), self.weight.to_doc());
        DocValue::Table(m)
    }
}

/// Exact state slot preserved for bit-exact inverse restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedStateEntry {
    pub index: usize,
    pub state: StateSpec,
}

impl IndexedStateEntry {
    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("index".to_string(), DocValue::Int(self.index as i64));
        m.insert("state".to_string(), self.state.to_doc());
        DocValue::Table(m)
    }
}

fn node_spec_to_doc(node: &NodeSpec) -> DocValue {
    let mut m = BTreeMap::new();
    m.insert(
        "attrs".to_string(),
        DocValue::Table(
            node.attrs
                .iter()
                .map(|(k, v)| (k.clone(), DocValue::Str(v.clone())))
                .collect(),
        ),
    );
    m.insert(
        "effects".to_string(),
        DocValue::Array(node.effects.iter().cloned().map(DocValue::Str).collect()),
    );
    m.insert(
        "input_ports".to_string(),
        DocValue::Table(
            node.input_ports
                .iter()
                .map(|(k, v)| (k.clone(), v.to_doc()))
                .collect(),
        ),
    );
    m.insert(
        "inputs".to_string(),
        DocValue::Array(node.inputs.iter().cloned().map(DocValue::Str).collect()),
    );
    m.insert("op".to_string(), DocValue::Str(node.op.clone()));
    m.insert(
        "op_version".to_string(),
        DocValue::Int(i64::from(node.op_version)),
    );
    m.insert(
        "output_ports".to_string(),
        DocValue::Table(
            node.output_ports
                .iter()
                .map(|(k, v)| (k.clone(), v.to_doc()))
                .collect(),
        ),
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
        "physical_layer".to_string(),
        node.physical_layer
            .map_or(DocValue::Null, |l| DocValue::Int(l as i64)),
    );
    m.insert(
        "region_id".to_string(),
        DocValue::Str(node.region_id.clone()),
    );
    m.insert(
        "stable_id".to_string(),
        DocValue::Str(node.stable_id.clone()),
    );
    DocValue::Table(m)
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
    /// Produces a complete canonical [`DocValue`] committing to EVERY semantic field of this
    /// operation (including all 12 `NodeSpec` fields, ports, indices, weights, states, observers).
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        self.to_doc()
    }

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
                m.insert("node".to_string(), node_spec_to_doc(node));
                m.insert(
                    "insert_index".to_string(),
                    insert_index.map_or(DocValue::Null, |idx| DocValue::Int(idx as i64)),
                );
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(
                        rewire_consumers
                            .iter()
                            .map(ConsumerRewire::to_doc)
                            .collect(),
                    ),
                );
                m.insert(
                    "region_slots".to_string(),
                    DocValue::Array(
                        region_slots
                            .iter()
                            .map(RegionMembershipSlot::to_doc)
                            .collect(),
                    ),
                );
                m.insert(
                    "new_weights".to_string(),
                    DocValue::Array(new_weights.iter().map(IndexedWeightEntry::to_doc).collect()),
                );
                m.insert(
                    "new_states".to_string(),
                    DocValue::Array(new_states.iter().map(IndexedStateEntry::to_doc).collect()),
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
                m.insert(
                    "expected_old_op".to_string(),
                    expected_old_op
                        .as_ref()
                        .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
                );
                m.insert("replacement".to_string(), node_spec_to_doc(replacement));
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(
                        rewire_consumers
                            .iter()
                            .map(ConsumerRewire::to_doc)
                            .collect(),
                    ),
                );
                m.insert(
                    "upsert_weights".to_string(),
                    DocValue::Array(
                        upsert_weights
                            .iter()
                            .map(IndexedWeightEntry::to_doc)
                            .collect(),
                    ),
                );
                m.insert(
                    "remove_weight_ids".to_string(),
                    DocValue::Array(
                        remove_weight_ids
                            .iter()
                            .cloned()
                            .map(DocValue::Str)
                            .collect(),
                    ),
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
                m.insert(
                    "expected_old_op".to_string(),
                    expected_old_op
                        .as_ref()
                        .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
                );
                m.insert(
                    "rewires".to_string(),
                    DocValue::Array(
                        rewire_consumers
                            .iter()
                            .map(ConsumerRewire::to_doc)
                            .collect(),
                    ),
                );
                m.insert(
                    "remove_weight_ids".to_string(),
                    DocValue::Array(
                        remove_weight_ids
                            .iter()
                            .cloned()
                            .map(DocValue::Str)
                            .collect(),
                    ),
                );
                m.insert(
                    "remove_state_ids".to_string(),
                    DocValue::Array(
                        remove_state_ids
                            .iter()
                            .cloned()
                            .map(DocValue::Str)
                            .collect(),
                    ),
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
                m.insert(
                    "insert_index".to_string(),
                    insert_index.map_or(DocValue::Null, |idx| DocValue::Int(idx as i64)),
                );
            }
            Self::DetachObserver { observer_id } => {
                m.insert(
                    "kind".to_string(),
                    DocValue::Str("DetachObserver".to_string()),
                );
                m.insert(
                    "observer_id".to_string(),
                    DocValue::Str(observer_id.clone()),
                );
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
                                    v.as_ref()
                                        .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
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
    /// Produces the full canonical [`DocValue`] over `expected_parent_digest` and every op.
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "digest_codec".to_string(),
            DocValue::Str("tv-edit-txn-payload/v2".to_string()),
        );
        m.insert(
            "expected_parent_digest".to_string(),
            DocValue::Str(self.expected_parent_digest.clone()),
        );
        m.insert(
            "ops".to_string(),
            DocValue::Array(self.ops.iter().map(TransactionalEditOp::to_doc).collect()),
        );
        DocValue::Table(m)
    }

    /// Computes canonical SHA-256 over the full batch payload (excluding nothing semantic)
    /// for idempotency conflict detection.
    #[must_use]
    pub fn payload_digest(&self) -> String {
        canonical_doc_sha256(&self.to_canonical_doc())
    }
}

/// Exact structured inverse batch emitted on successful commit so reverse-order undo restores
/// the exact original canonical semantic digest (`A3.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InverseEditBatch {
    pub original_operation_id: String,
    pub parent_digest_before: String,
    pub result_digest_after: String,
    pub inverse_digest: String,
    pub undo_batch: TransactionalEditBatch,
}

impl InverseEditBatch {
    #[must_use]
    fn new(
        original_operation_id: String,
        parent_digest_before: String,
        result_digest_after: String,
        undo_batch: TransactionalEditBatch,
    ) -> Self {
        let mut batch = Self {
            original_operation_id,
            parent_digest_before,
            result_digest_after,
            inverse_digest: String::new(),
            undo_batch,
        };
        batch.inverse_digest = batch.compute_digest();
        batch
    }

    /// Computes the canonical SHA-256 integrity digest over all semantic fields of this inverse.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "digest_codec".to_string(),
            DocValue::Str("tv-edit-inverse/v1".to_string()),
        );
        m.insert(
            "original_operation_id".to_string(),
            DocValue::Str(self.original_operation_id.clone()),
        );
        m.insert(
            "parent_digest_before".to_string(),
            DocValue::Str(self.parent_digest_before.clone()),
        );
        m.insert(
            "result_digest_after".to_string(),
            DocValue::Str(self.result_digest_after.clone()),
        );
        m.insert(
            "undo_operation_id".to_string(),
            DocValue::Str(self.undo_batch.operation_id.clone()),
        );
        m.insert(
            "undo_payload_digest".to_string(),
            DocValue::Str(self.undo_batch.payload_digest()),
        );
        canonical_doc_sha256(&DocValue::Table(m))
    }

    /// Verifies that `inverse_digest` matches the canonical contents of this inverse batch and
    /// that `undo_batch.expected_parent_digest == result_digest_after`.
    pub fn verify_integrity(&self) -> CoreResult<()> {
        if self.original_operation_id.trim().is_empty()
            || self.parent_digest_before.trim().is_empty()
            || self.result_digest_after.trim().is_empty()
            || self.undo_batch.operation_id.trim().is_empty()
            || self.inverse_digest.trim().is_empty()
        {
            return Err(CoreError::ArtifactCorrupted(
                "InverseEditBatch contains empty required digest or operation identifier",
            ));
        }
        if self.undo_batch.expected_parent_digest != self.result_digest_after {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.result_digest_after,
                Some(self.undo_batch.operation_id.clone()),
                Some("expected_parent_digest".to_string()),
                &self.result_digest_after,
                &self.undo_batch.expected_parent_digest,
                "inverse undo_batch expected_parent_digest must match result_digest_after",
            )));
        }
        let recomputed = self.compute_digest();
        if self.inverse_digest != recomputed {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &self.result_digest_after,
                Some(self.undo_batch.operation_id.clone()),
                Some("inverse_digest".to_string()),
                recomputed,
                &self.inverse_digest,
                "inverse batch digest mismatch (tampered or corrupted inverse)",
            )));
        }
        Ok(())
    }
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
            return Err(CoreError::Config(
                "TransactionalEditBatch.operation_id cannot be empty",
            ));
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
        let inverse = InverseEditBatch::new(
            batch.operation_id.clone(),
            parent_digest.clone(),
            new_digest.clone(),
            TransactionalEditBatch {
                expected_parent_digest: new_digest.clone(),
                operation_id: format!("undo:{}", batch.operation_id),
                ops: inverse_ops_forward_order,
            },
        );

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
    ///
    /// Verifies the inverse integrity digest, ledger consistency (when original op is in the
    /// ledger), current edited graph validity & digest, AND verifies that applying the inverse on
    /// a private clone restores the exact `parent_digest_before` BEFORE committing anything.
    /// On ANY error, pre-undo graph state and idempotency ledger remain completely untouched.
    pub fn apply_inverse(&mut self, inverse: &InverseEditBatch) -> CoreResult<EditTxnReceipt> {
        inverse.verify_integrity()?;
        let undo_batch = &inverse.undo_batch;
        let undo_payload_digest = undo_batch.payload_digest();

        // 1. Safe idempotent replay if this exact undo was already committed.
        if let Some(existing) = self.idempotency_ledger.get(&undo_batch.operation_id) {
            if existing.payload_digest == undo_payload_digest
                && existing.parent_digest == inverse.result_digest_after
                && existing.result_digest == inverse.parent_digest_before
            {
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
                Some(undo_batch.operation_id.clone()),
                Some("operation_id".to_string()),
                existing.payload_digest.clone(),
                undo_payload_digest,
                "undo operation_id was already committed with a different inverse payload",
            )));
        }

        // 2. If the original forward op is recorded in this editor's ledger, verify exact parity!
        if let Some(orig) = self.idempotency_ledger.get(&inverse.original_operation_id) {
            if orig.inverse.inverse_digest != inverse.inverse_digest
                || orig.parent_digest != inverse.parent_digest_before
                || orig.result_digest != inverse.result_digest_after
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightDigest,
                    self.current.semantic_digest(),
                    Some(inverse.original_operation_id.clone()),
                    Some("inverse_digest".to_string()),
                    orig.inverse.inverse_digest.clone(),
                    inverse.inverse_digest.clone(),
                    "inverse does not match the authoritative inverse recorded at commit time",
                )));
            }
        }

        // 3. Verify the actual edited graph integrity and CAS digest BEFORE running undo ops!
        if self.current.spec().nodes.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "current edited graph has zero nodes; refusing undo",
            ));
        }
        let recomputed_current = self.current.spec().semantic_digest();
        let current_digest = self.current.semantic_digest().to_string();
        if recomputed_current != current_digest {
            return Err(CoreError::ArtifactCorrupted(
                "current edited graph failed semantic digest self-verification before undo",
            ));
        }
        if current_digest != inverse.result_digest_after {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &current_digest,
                Some(undo_batch.operation_id.clone()),
                Some("result_digest_after".to_string()),
                &inverse.result_digest_after,
                &current_digest,
                "edited graph digest does not match inverse.result_digest_after",
            )));
        }

        // 4. Execute undo ops on a private clone and verify full restored graph + exact digest!
        let mut working = self.current.spec().clone();
        let mut reapply_ops_forward_order: Vec<TransactionalEditOp> =
            Vec::with_capacity(undo_batch.ops.len());
        for op in &undo_batch.ops {
            let inv = apply_single_op_on_clone(&mut working, op, &current_digest)?;
            reapply_ops_forward_order.push(inv);
        }
        let sealed = VerifiedGraph::verify_and_seal(working)?;
        let restored_digest = sealed.semantic_digest().to_string();
        if restored_digest != inverse.parent_digest_before {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &restored_digest,
                Some(undo_batch.operation_id.clone()),
                Some("parent_digest_before".to_string()),
                &inverse.parent_digest_before,
                &restored_digest,
                "undo did not restore exact parent_digest_before; pre-undo state kept intact",
            )));
        }

        reapply_ops_forward_order.reverse();
        let reapply_inverse = InverseEditBatch::new(
            undo_batch.operation_id.clone(),
            current_digest.clone(),
            restored_digest.clone(),
            TransactionalEditBatch {
                expected_parent_digest: restored_digest.clone(),
                operation_id: format!("undo:{}", undo_batch.operation_id),
                ops: reapply_ops_forward_order,
            },
        );

        // 5. Atomic commit only after exact restored digest parity is proven.
        self.current = sealed;
        self.idempotency_ledger.insert(
            undo_batch.operation_id.clone(),
            IdempotencyEntry {
                operation_id: undo_batch.operation_id.clone(),
                payload_digest: undo_payload_digest,
                parent_digest: current_digest.clone(),
                result_digest: restored_digest.clone(),
                inverse: reapply_inverse.clone(),
            },
        );

        Ok(EditTxnReceipt {
            operation_id: undo_batch.operation_id.clone(),
            parent_digest: current_digest,
            new_digest: restored_digest,
            replayed_idempotently: false,
            inverse: reapply_inverse,
        })
    }

    /// Independently verifies an external edited [`GraphSpec`] and applies `inverse`, rejecting
    /// empty/corrupted graphs or tampered inverses while guaranteeing exact pre-edit digest parity.
    pub fn undo_edited_graph(
        edited_spec: &GraphSpec,
        inverse: &InverseEditBatch,
    ) -> CoreResult<VerifiedGraph> {
        inverse.verify_integrity()?;
        if edited_spec.nodes.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "edited graph has zero nodes; cannot apply undo",
            ));
        }
        let verified_edited = VerifiedGraph::verify_and_seal(edited_spec.clone())?;
        if verified_edited.semantic_digest() != inverse.result_digest_after {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                verified_edited.semantic_digest(),
                Some(inverse.undo_batch.operation_id.clone()),
                Some("result_digest_after".to_string()),
                &inverse.result_digest_after,
                verified_edited.semantic_digest(),
                "edited graph digest does not match inverse.result_digest_after",
            )));
        }
        let mut editor = Self::new(verified_edited);
        let receipt = editor.apply_inverse(inverse)?;
        if receipt.new_digest != inverse.parent_digest_before {
            return Err(CoreError::ArtifactCorrupted(
                "undo did not restore original parent_digest_before",
            ));
        }
        Ok(editor.current)
    }

    /// Parses and verifies serialized edited graph JSON before applying `inverse`.
    pub fn undo_edited_graph_json(
        edited_json: &str,
        inverse: &InverseEditBatch,
    ) -> CoreResult<VerifiedGraph> {
        if edited_json.trim().is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "edited graph JSON is empty; cannot apply undo",
            ));
        }
        let spec = parse_graph_spec_with_metadata(edited_json)?;
        Self::undo_edited_graph(&spec, inverse)
    }
}

fn parse_dtype_label(s: &str) -> CoreResult<DType> {
    match s {
        "FP32" => Ok(DType::FP32),
        "FP16" => Ok(DType::FP16),
        "BF16" => Ok(DType::BF16),
        "FP8E4M3" => Ok(DType::FP8E4M3),
        "FP8E5M2" => Ok(DType::FP8E5M2),
        "FP8E8M0" | "F8_E8M0" | "UE8M0" => Ok(DType::FP8E8M0),
        "INT8" => Ok(DType::INT8),
        "INT32" => Ok(DType::INT32),
        _ => Err(CoreError::ArtifactCorrupted(
            "unknown DType in edited graph JSON",
        )),
    }
}

fn parse_token_selector_label(s: &str) -> CoreResult<TokenSelector> {
    if s == "LastValid" {
        return Ok(TokenSelector::LastValid);
    }
    if s == "MeanPool" {
        return Ok(TokenSelector::MeanPool);
    }
    if let Some(inner) = s
        .strip_prefix("Range { ")
        .and_then(|r| r.strip_suffix(" }"))
    {
        let mut start = None;
        let mut end = None;
        for part in inner.split(", ") {
            if let Some(v) = part.strip_prefix("start: ") {
                start = v.parse::<usize>().ok();
            } else if let Some(v) = part.strip_prefix("end: ") {
                end = v.parse::<usize>().ok();
            }
        }
        if let (Some(start), Some(end)) = (start, end) {
            return Ok(TokenSelector::Range { start, end });
        }
    }
    Err(CoreError::ArtifactCorrupted(
        "unsupported TokenSelector in edited graph JSON",
    ))
}

fn parse_graph_spec_with_metadata(raw: &str) -> CoreResult<GraphSpec> {
    let mut spec = GraphSpec::from_json_str(raw)?;
    let doc = parse_json_doc(raw)?;
    let str_list = |obj: &DocValue, k: &str| -> Vec<String> {
        obj.get(k)
            .and_then(DocValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };

    if let Some(arr) = doc.get("regions").and_then(DocValue::as_array) {
        let mut regions = Vec::with_capacity(arr.len());
        for rv in arr {
            let region_id = rv
                .get("region_id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("region missing region_id"))?
                .to_string();
            let kind_str = rv
                .get("kind")
                .and_then(DocValue::as_str)
                .unwrap_or("Sequence");
            let kind = if kind_str == "Sequence" {
                RegionKind::Sequence
            } else {
                return Err(CoreError::ArtifactCorrupted(
                    "unsupported RegionKind in edited graph JSON",
                ));
            };
            regions.push(RegionSpec {
                region_id,
                kind,
                node_ids: str_list(rv, "node_ids"),
                state_ids: str_list(rv, "state_ids"),
            });
        }
        spec.regions = regions;
    }

    if let Some(arr) = doc.get("states").and_then(DocValue::as_array) {
        let mut states = Vec::with_capacity(arr.len());
        for sv in arr {
            let state_id = sv
                .get("state_id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("state missing state_id"))?
                .to_string();
            let kind_str = sv
                .get("kind")
                .and_then(DocValue::as_str)
                .unwrap_or("FullKv");
            let kind = match kind_str {
                "FullKv" => StateKind::FullKv,
                "PosTable" => StateKind::PosTable,
                "DeltaNetRecurrent" => StateKind::DeltaNetRecurrent,
                "PleNgram" => StateKind::PleNgram,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unsupported StateKind in edited graph JSON",
                    ));
                }
            };
            let rollback_strategy = match sv
                .get("rollback_strategy")
                .and_then(DocValue::as_str)
                .unwrap_or("SnapshotRestore")
            {
                "TwoPhaseShadowBuffer" => RollbackStrategy::TwoPhaseShadowBuffer,
                "SnapshotRestore" => RollbackStrategy::SnapshotRestore,
                "ColdReplay" => RollbackStrategy::ColdReplay,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unsupported RollbackStrategy in edited graph JSON",
                    ));
                }
            };
            let slot_index = sv
                .get("slot_index")
                .and_then(DocValue::as_usize)
                .unwrap_or(0);
            states.push(StateSpec {
                state_id,
                kind,
                slot_index,
                readers: str_list(sv, "readers"),
                writers: str_list(sv, "writers"),
                rollback_strategy,
            });
        }
        spec.states = states;
    }

    if let Some(arr) = doc.get("observers").and_then(DocValue::as_array) {
        let mut observers = Vec::with_capacity(arr.len());
        for ov in arr {
            let id = ov
                .get("id")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("observer missing id"))?
                .to_string();
            let site_selector = ov
                .get("site_selector")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing site_selector",
                ))?
                .to_string();
            let port = ov
                .get("port")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted("observer missing port"))?
                .to_string();
            let dtype =
                parse_dtype_label(ov.get("dtype").and_then(DocValue::as_str).unwrap_or("FP32"))?;
            let token_selector = parse_token_selector_label(
                ov.get("token_selector")
                    .and_then(DocValue::as_str)
                    .unwrap_or("LastValid"),
            )?;
            let on_missing = match ov
                .get("on_missing")
                .and_then(DocValue::as_str)
                .unwrap_or("Error")
            {
                "Error" => MissingPolicy::Error,
                "Skip" => MissingPolicy::Skip,
                _ => {
                    return Err(CoreError::ArtifactCorrupted(
                        "unsupported MissingPolicy in edited graph JSON",
                    ));
                }
            };
            let max_single_bytes = ov
                .get("max_single_bytes")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing max_single_bytes",
                ))?;
            let max_total_bytes = ov
                .get("max_total_bytes")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactCorrupted(
                    "observer missing max_total_bytes",
                ))?;
            let retention = ov
                .get("retention")
                .and_then(DocValue::as_str)
                .unwrap_or("step")
                .to_string();
            observers.push(ObserverSpec {
                id,
                site_selector,
                port,
                channels: str_list(ov, "channels"),
                token_selector,
                dtype,
                retention,
                max_single_bytes,
                max_total_bytes,
                on_missing,
            });
        }
        spec.observers = observers;
    }

    Ok(spec)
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
                && spec
                    .nodes
                    .iter()
                    .any(|n| n.stable_id == replacement.stable_id)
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
            let mut inv_removed_weights: Vec<IndexedWeightEntry> = Vec::new();
            let mut inv_upsert_weights: Vec<IndexedWeightEntry> = Vec::new();
            let mut inv_remove_weight_ids: Vec<String> = Vec::new();

            for rm_id in remove_weight_ids {
                if let Some(w_idx) = spec.weights.iter().position(|w| w.param_id == *rm_id) {
                    let removed = spec.weights.remove(w_idx);
                    inv_removed_weights.push(IndexedWeightEntry {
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
            // Re-insert removed weights in reverse removal order so exact vector positions restore.
            inv_removed_weights.reverse();
            inv_upsert_weights.extend(inv_removed_weights);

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
            let pos = insert_index
                .unwrap_or(spec.observers.len())
                .min(spec.observers.len());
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
            let touched_keys: BTreeSet<&String> =
                set_attrs.keys().chain(remove_attrs.iter()).collect();
            let pre_snapshot: BTreeMap<String, Option<String>> = touched_keys
                .iter()
                .map(|k| ((*k).clone(), node.attrs.get(*k).cloned()))
                .collect();
            for (k, v) in set_attrs {
                node.attrs.insert(k.clone(), v.clone());
            }
            for k in remove_attrs {
                node.attrs.remove(k);
            }
            let mut inv_expected = BTreeMap::new();
            let mut inv_set = BTreeMap::new();
            let mut inv_remove = Vec::new();
            for (k, prev) in pre_snapshot {
                inv_expected.insert(k.clone(), node.attrs.get(&k).cloned());
                match prev {
                    Some(old_val) => {
                        inv_set.insert(k, old_val);
                    }
                    None => inv_remove.push(k),
                }
            }
            Ok(TransactionalEditOp::UpdateNodeAttrs {
                target_node_id: target_node_id.clone(),
                expected_old_attrs: inv_expected,
                set_attrs: inv_set,
                remove_attrs: inv_remove,
            })
        }
        TransactionalEditOp::SetOutputs {
            add_outputs,
            remove_outputs,
        } => {
            let touched_keys: BTreeSet<&String> =
                remove_outputs.iter().chain(add_outputs.keys()).collect();
            let pre_snapshot: BTreeMap<String, Option<PortSpec>> = touched_keys
                .iter()
                .map(|k| ((*k).clone(), spec.outputs.get(*k).cloned()))
                .collect();
            for rm in remove_outputs {
                if spec.outputs.remove(rm).is_none() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        graph_digest,
                        None,
                        Some(rm.clone()),
                        "existing graph output to remove",
                        rm,
                        "only remove declared graph outputs",
                    )));
                }
            }
            for (k, port) in add_outputs {
                spec.outputs.insert(k.clone(), port.clone());
            }
            let mut inv_add = BTreeMap::new();
            let mut inv_remove = Vec::new();
            for (k, prev) in pre_snapshot {
                match prev {
                    Some(old_port) => {
                        inv_add.insert(k, old_port);
                    }
                    None => {
                        if spec.outputs.contains_key(&k) {
                            inv_remove.push(k);
                        }
                    }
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
#[path = "edit_txn_tests.rs"]
mod tests;
