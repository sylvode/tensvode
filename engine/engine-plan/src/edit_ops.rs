//! Distinct validated graph edit operations (`attach`, `detach`, `insert_after`, `replace`,
//! `branch`, `bypass`) built atop [`crate::edit_txn`] (`A3.02`).
//!
//! Enforces strict semantic invariants:
//! - `attach`: read-only observer attachment leaves main-chain outputs bit-identical; `detach`
//!   frees all attached observer nodes, specs, outputs, and weights.
//! - `insert_after`: rewires ONLY the explicitly targeted consumers.
//! - `replace`: nonzero positive control changes target consumers while leaving unrelated
//!   branches untouched.
//! - `branch`: adds a parallel read-only named output branch without altering the main chain.
//! - `bypass`: requires an explicit [`StateMigrationStrategy`] and strictly REJECTS stateful
//!   bypass without a valid migration plan or missing consumer.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{NodeSpec, ObserverSpec, OpRegistry, PortSpec, WeightRef};

use crate::edit_txn::{
    ConsumerRewire, EditTxnReceipt, IndexedWeightEntry, RegionMembershipSlot,
    TransactionalEditBatch, TransactionalEditOp, TransactionalGraphEditor,
};

/// Mandatory state handling policy for [`bypass_node`] (`A3.02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateMigrationStrategy {
    /// Only valid when the bypassed node has ZERO state dependencies/writes.
    Stateless,
    /// Bypasses a stateful node by triggering cold replay from a verified snapshot digest.
    ColdReplayFromSnapshot { snapshot_digest: String },
    /// Bypasses a stateful node via an explicit verified state transformation covering every
    /// state slot written by that node.
    ExplicitTransform {
        transform_id: String,
        covered_state_ids: Vec<String>,
    },
}

/// Request for read-only observer attachment (`attach`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachObserverRequest {
    pub operation_id: String,
    pub observer_node_id: String,
    pub source_value: String,
    pub region_id: String,
    pub observer_spec: Option<ObserverSpec>,
}

/// Request for observer removal (`detach`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetachObserverRequest {
    pub operation_id: String,
    pub observer_node_id: String,
    pub observer_spec_id: Option<String>,
}

/// Request for selective post-anchor insertion (`insert_after`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InsertAfterRequest {
    pub operation_id: String,
    pub anchor_node_id: String,
    pub anchor_output_value: String,
    pub inserted_node: NodeSpec,
    pub target_consumers: Vec<String>,
    pub new_weights: Vec<WeightRef>,
}

/// Request for node replacement (`replace`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplaceNodeRequest {
    pub operation_id: String,
    pub target_node_id: String,
    pub expected_old_op: Option<String>,
    pub replacement: NodeSpec,
    pub target_consumers: Vec<String>,
    pub new_weights: Vec<WeightRef>,
    pub remove_weight_ids: Vec<String>,
}

/// Request for parallel read-only named output branch (`branch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachBranchRequest {
    pub operation_id: String,
    pub branch_node: NodeSpec,
    pub output_name: String,
    pub output_port: PortSpec,
    pub new_weights: Vec<WeightRef>,
}

/// Request for controlled node bypass (`bypass`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BypassNodeRequest {
    pub operation_id: String,
    pub target_node_id: String,
    pub bypass_source_value: String,
    pub target_consumers: Vec<String>,
    pub strategy: StateMigrationStrategy,
}

fn is_stateful_effect(eff: &str) -> bool {
    eff.starts_with("state_write:")
        || eff.starts_with("state_read:")
        || eff.starts_with("state_ref:")
        || matches!(
            eff,
            "kv_write"
                | "shortconv_write"
                | "deltanet_state"
                | "mamba_state"
                | "global_state"
                | "implicit_global_state"
        )
}

/// Attaches a read-only `TapObserver` node (and optional [`ObserverSpec`]) reading from
/// `source_value` WITHOUT rewiring any main-chain consumers (`A3.02`).
pub fn attach_read_only_observer(
    editor: &mut TransactionalGraphEditor,
    req: &AttachObserverRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    let source_exists = spec.inputs.contains_key(&req.source_value)
        || spec
            .nodes
            .iter()
            .any(|n| n.outputs.iter().any(|o| o == &req.source_value));
    if !source_exists {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.observer_node_id.clone()),
            Some(req.source_value.clone()),
            "existing graph input or node output value",
            &req.source_value,
            "attach read-only observer to an existing SSA value",
        )));
    }

    let obs_node = NodeSpec {
        stable_id: req.observer_node_id.clone(),
        op: "TapObserver".to_string(),
        op_version: 1,
        region_id: req.region_id.clone(),
        physical_layer: None,
        attrs: BTreeMap::from([("mode".to_string(), "read_only_observer".to_string())]),
        inputs: vec![req.source_value.clone()],
        outputs: Vec::new(),
        output_ports: BTreeMap::new(),
        input_ports: BTreeMap::new(),
        params: Vec::new(),
        effects: vec!["read_only".to_string()],
    };

    let region_slots = spec
        .regions
        .iter()
        .find(|r| r.region_id == req.region_id)
        .map(|r| {
            vec![RegionMembershipSlot {
                region_id: r.region_id.clone(),
                node_pos: r.node_ids.len(),
            }]
        })
        .unwrap_or_default();

    let mut ops = vec![TransactionalEditOp::AddNode {
        node: obs_node,
        insert_index: None,
        rewire_consumers: Vec::new(),
        region_slots,
        new_weights: Vec::new(),
        new_states: Vec::new(),
    }];
    if let Some(ref obs_spec) = req.observer_spec {
        ops.push(TransactionalEditOp::AttachObserver {
            observer: obs_spec.clone(),
            insert_index: None,
        });
    }

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops,
    })
}

/// Detaches an attached read-only observer (or branch observer) and frees all observer nodes,
/// specs, observer-only weights, and observer-only outputs (`A3.02`).
pub fn detach_observer(
    editor: &mut TransactionalGraphEditor,
    req: &DetachObserverRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    let Some(target) = spec
        .nodes
        .iter()
        .find(|n| n.stable_id == req.observer_node_id)
    else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.observer_node_id.clone()),
            None,
            "existing attached observer node",
            &req.observer_node_id,
            "detach only an existing observer node",
        )));
    };
    let is_read_only_obs =
        target.op == "TapObserver" || target.effects.iter().any(|e| e == "read_only");
    if !is_read_only_obs {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.observer_node_id.clone()),
            Some("effects".to_string()),
            "read-only observer or TapObserver node",
            format!("op={} effects={:?}", target.op, target.effects),
            "use bypass_node instead of detach_observer for main-chain compute nodes",
        )));
    }
    // Reject if any downstream node consumes any output produced by this node!
    for other in &spec.nodes {
        if other.stable_id == target.stable_id {
            continue;
        }
        for out in &target.outputs {
            if other.inputs.iter().any(|i| i == out) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &digest,
                    Some(target.stable_id.clone()),
                    Some(other.stable_id.clone()),
                    "zero downstream consumers before detach",
                    format!("node `{}` still consumes `{out}`", other.stable_id),
                    "detach only terminal observers or rewire consumers first",
                )));
            }
        }
    }

    let remove_outputs: Vec<String> = target
        .outputs
        .iter()
        .filter(|o| spec.outputs.contains_key(*o))
        .cloned()
        .collect();
    let shared_elsewhere: BTreeSet<&str> = spec
        .nodes
        .iter()
        .filter(|n| n.stable_id != target.stable_id)
        .flat_map(|n| n.params.iter().map(String::as_str))
        .collect();
    let remove_weight_ids: Vec<String> = target
        .params
        .iter()
        .filter(|p| !shared_elsewhere.contains(p.as_str()))
        .cloned()
        .collect();

    let mut ops = Vec::new();
    if !remove_outputs.is_empty() {
        ops.push(TransactionalEditOp::SetOutputs {
            add_outputs: BTreeMap::new(),
            remove_outputs,
        });
    }
    if let Some(ref obs_id) = req.observer_spec_id {
        ops.push(TransactionalEditOp::DetachObserver {
            observer_id: obs_id.clone(),
        });
    }
    ops.push(TransactionalEditOp::RemoveNode {
        target_node_id: target.stable_id.clone(),
        expected_old_op: Some(target.op.clone()),
        rewire_consumers: Vec::new(),
        remove_weight_ids,
        remove_state_ids: Vec::new(),
    });

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops,
    })
}

/// Inserts `inserted_node` immediately after `anchor_node_id` and rewires ONLY the explicitly
/// listed `target_consumers` (`A3.02`).
pub fn insert_after(
    editor: &mut TransactionalGraphEditor,
    req: &InsertAfterRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    let Some(anchor_pos) = spec
        .nodes
        .iter()
        .position(|n| n.stable_id == req.anchor_node_id)
    else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.anchor_node_id.clone()),
            None,
            "existing anchor node stable_id",
            &req.anchor_node_id,
            "insert_after requires an existing anchor node",
        )));
    };
    if !spec.nodes[anchor_pos]
        .outputs
        .iter()
        .any(|o| o == &req.anchor_output_value)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.anchor_node_id.clone()),
            Some(req.anchor_output_value.clone()),
            "output produced by anchor node",
            &req.anchor_output_value,
            "specify an output value actually produced by anchor_node_id",
        )));
    }
    if req.target_consumers.is_empty() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.inserted_node.stable_id.clone()),
            Some("target_consumers".to_string()),
            ">= 1 explicit downstream consumer node",
            "[]",
            "insert_after must explicitly specify which consumers to rewire",
        )));
    }
    let Some(new_out) = req.inserted_node.outputs.first() else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.inserted_node.stable_id.clone()),
            Some("outputs".to_string()),
            "at least 1 output value on inserted_node",
            "[]",
            "inserted_node must produce an output to wire into target_consumers",
        )));
    };
    if !req
        .inserted_node
        .inputs
        .iter()
        .any(|i| i == &req.anchor_output_value)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.inserted_node.stable_id.clone()),
            Some("inputs".to_string()),
            format!("input reading `{}`", req.anchor_output_value),
            format!("{:?}", req.inserted_node.inputs),
            "inserted_node must consume anchor_output_value",
        )));
    }

    let rewires: Vec<ConsumerRewire> = req
        .target_consumers
        .iter()
        .map(|cid| ConsumerRewire {
            consumer_node_id: cid.clone(),
            old_input: req.anchor_output_value.clone(),
            new_input: new_out.clone(),
        })
        .collect();

    let region_slots = spec
        .regions
        .iter()
        .find(|r| r.region_id == req.inserted_node.region_id)
        .map(|r| {
            let pos = r
                .node_ids
                .iter()
                .position(|id| id == &req.anchor_node_id)
                .map_or(r.node_ids.len(), |i| i + 1);
            vec![RegionMembershipSlot {
                region_id: r.region_id.clone(),
                node_pos: pos,
            }]
        })
        .unwrap_or_default();

    let base_w_len = spec.weights.len();
    let new_weights = req
        .new_weights
        .iter()
        .enumerate()
        .map(|(i, w)| IndexedWeightEntry {
            index: base_w_len + i,
            weight: w.clone(),
        })
        .collect();

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops: vec![TransactionalEditOp::AddNode {
            node: req.inserted_node.clone(),
            insert_index: Some(anchor_pos + 1),
            rewire_consumers: rewires,
            region_slots,
            new_weights,
            new_states: Vec::new(),
        }],
    })
}

/// Replaces `target_node_id` with `replacement`, rewiring specified consumers if output value
/// names changed and running full graph verification (`A3.02`).
pub fn replace_node(
    editor: &mut TransactionalGraphEditor,
    req: &ReplaceNodeRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    let Some(old_node) = spec
        .nodes
        .iter()
        .find(|n| n.stable_id == req.target_node_id)
    else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.target_node_id.clone()),
            None,
            "existing node stable_id",
            &req.target_node_id,
            "replace_node requires an existing target node",
        )));
    };

    let mut rewires = Vec::new();
    if let (Some(old_out), Some(new_out)) =
        (old_node.outputs.first(), req.replacement.outputs.first())
    {
        if old_out != new_out {
            if req.target_consumers.is_empty() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &digest,
                    Some(req.target_node_id.clone()),
                    Some("target_consumers".to_string()),
                    "explicit target_consumers when replacement changes output name",
                    "[]",
                    "specify consumers to rewire to the replacement output",
                )));
            }
            for cid in &req.target_consumers {
                rewires.push(ConsumerRewire {
                    consumer_node_id: cid.clone(),
                    old_input: old_out.clone(),
                    new_input: new_out.clone(),
                });
            }
        }
    }

    let base_w_len = spec.weights.len();
    let upsert_weights = req
        .new_weights
        .iter()
        .enumerate()
        .map(|(i, w)| IndexedWeightEntry {
            index: base_w_len + i,
            weight: w.clone(),
        })
        .collect();

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops: vec![TransactionalEditOp::ReplaceNode {
            target_node_id: req.target_node_id.clone(),
            expected_old_op: req.expected_old_op.clone(),
            replacement: req.replacement.clone(),
            rewire_consumers: rewires,
            upsert_weights,
            remove_weight_ids: req.remove_weight_ids.clone(),
        }],
    })
}

/// Attaches a parallel read-only named output branch without modifying or rewiring main-chain
/// consumers (`A3.02`).
pub fn attach_parallel_branch(
    editor: &mut TransactionalGraphEditor,
    req: &AttachBranchRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    if spec.outputs.contains_key(&req.output_name) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.branch_node.stable_id.clone()),
            Some(req.output_name.clone()),
            "distinct named output for parallel branch",
            format!("output `{}` already exists", req.output_name),
            "choose a unique output name for the parallel branch",
        )));
    }
    if !req
        .branch_node
        .outputs
        .iter()
        .any(|o| o == &req.output_name)
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.branch_node.stable_id.clone()),
            Some(req.output_name.clone()),
            format!("branch node producing `{}`", req.output_name),
            format!("{:?}", req.branch_node.outputs),
            "include output_name in branch_node.outputs",
        )));
    }
    if !req.branch_node.effects.iter().any(|e| e == "read_only") {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StateIncompatible,
            &digest,
            Some(req.branch_node.stable_id.clone()),
            Some("effects".to_string()),
            "read_only effect on parallel branch node",
            format!("{:?}", req.branch_node.effects),
            "mark parallel branch node read_only so it cannot mutate main-chain state",
        )));
    }

    let region_slots = spec
        .regions
        .iter()
        .find(|r| r.region_id == req.branch_node.region_id)
        .map(|r| {
            vec![RegionMembershipSlot {
                region_id: r.region_id.clone(),
                node_pos: r.node_ids.len(),
            }]
        })
        .unwrap_or_default();

    let base_w_len = spec.weights.len();
    let new_weights = req
        .new_weights
        .iter()
        .enumerate()
        .map(|(i, w)| IndexedWeightEntry {
            index: base_w_len + i,
            weight: w.clone(),
        })
        .collect();

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops: vec![
            TransactionalEditOp::AddNode {
                node: req.branch_node.clone(),
                insert_index: None,
                rewire_consumers: Vec::new(),
                region_slots,
                new_weights,
                new_states: Vec::new(),
            },
            TransactionalEditOp::SetOutputs {
                add_outputs: BTreeMap::from([(req.output_name.clone(), req.output_port.clone())]),
                remove_outputs: Vec::new(),
            },
        ],
    })
}

/// Bypasses `target_node_id`, rewiring all `target_consumers` to `bypass_source_value`, while
/// strictly enforcing [`StateMigrationStrategy`] for any stateful node (`A3.02`).
pub fn bypass_node(
    editor: &mut TransactionalGraphEditor,
    req: &BypassNodeRequest,
) -> CoreResult<EditTxnReceipt> {
    let spec = editor.current_graph().spec();
    let digest = editor.current_digest().to_string();

    let Some(target) = spec
        .nodes
        .iter()
        .find(|n| n.stable_id == req.target_node_id)
    else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.target_node_id.clone()),
            None,
            "existing node stable_id",
            &req.target_node_id,
            "bypass_node requires an existing target node",
        )));
    };
    if req.target_consumers.is_empty() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::ValueUnknown,
            &digest,
            Some(req.target_node_id.clone()),
            Some("target_consumers".to_string()),
            ">= 1 explicit downstream consumer node",
            "[]",
            "bypass_node must explicitly list downstream consumers to rewire",
        )));
    }
    let Some(target_out) = target.outputs.first() else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.target_node_id.clone()),
            Some("outputs".to_string()),
            "node with at least 1 output value",
            "[]",
            "cannot bypass a node with zero outputs",
        )));
    };
    // Forbid bypassing a node that exclusively produces an active required graph output!
    if spec.outputs.contains_key(target_out) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            Some(req.target_node_id.clone()),
            Some(target_out.clone()),
            "non-terminal node not directly exporting required graph output",
            format!("node produces active graph output `{target_out}`"),
            "explicitly disable or rebind required graph outputs before bypassing producer",
        )));
    }

    // Check whether target node is stateful via OpRegistry, effects, or StateSpec writers!
    let registry = OpRegistry::default_catalog();
    let op_is_stateful = registry
        .lookup(&target.op, target.op_version)
        .is_some_and(|s| s.stateful);
    let effect_is_stateful = target.effects.iter().any(|e| is_stateful_effect(e));
    let owned_state_ids: Vec<String> = spec
        .states
        .iter()
        .filter(|st| st.writers.iter().any(|w| w == &target.stable_id))
        .map(|st| st.state_id.clone())
        .collect();
    let is_stateful = op_is_stateful || effect_is_stateful || !owned_state_ids.is_empty();

    if is_stateful {
        match &req.strategy {
            StateMigrationStrategy::Stateless => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(target.stable_id.clone()),
                    Some("state_migration_strategy".to_string()),
                    "ColdReplayFromSnapshot or ExplicitTransform for stateful bypass",
                    "StateMigrationStrategy::Stateless on stateful node",
                    "stateful node bypass REQUIRES an explicit state migration or cold replay plan",
                )));
            }
            StateMigrationStrategy::ColdReplayFromSnapshot { snapshot_digest } => {
                if snapshot_digest.trim().is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(target.stable_id.clone()),
                        Some("snapshot_digest".to_string()),
                        "non-empty verified snapshot_digest for cold replay",
                        "<empty>",
                        "supply a verified snapshot digest when bypassing a stateful node",
                    )));
                }
            }
            StateMigrationStrategy::ExplicitTransform {
                transform_id,
                covered_state_ids,
            } => {
                if transform_id.trim().is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        &digest,
                        Some(target.stable_id.clone()),
                        Some("transform_id".to_string()),
                        "non-empty transform_id",
                        "<empty>",
                        "provide an explicit state transform identifier",
                    )));
                }
                for sid in &owned_state_ids {
                    if !covered_state_ids.iter().any(|c| c == sid) {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::StateIncompatible,
                            &digest,
                            Some(target.stable_id.clone()),
                            Some(sid.clone()),
                            format!("ExplicitTransform covering state `{sid}`"),
                            format!("covered={covered_state_ids:?}"),
                            "every state slot written by the bypassed node must be covered",
                        )));
                    }
                }
            }
        }
    }

    let rewires: Vec<ConsumerRewire> = req
        .target_consumers
        .iter()
        .map(|cid| ConsumerRewire {
            consumer_node_id: cid.clone(),
            old_input: target_out.clone(),
            new_input: req.bypass_source_value.clone(),
        })
        .collect();

    let shared_weights: BTreeSet<&str> = spec
        .nodes
        .iter()
        .filter(|n| n.stable_id != target.stable_id)
        .flat_map(|n| n.params.iter().map(String::as_str))
        .collect();
    let remove_weight_ids: Vec<String> = target
        .params
        .iter()
        .filter(|p| !shared_weights.contains(p.as_str()))
        .cloned()
        .collect();

    editor.apply_batch(&TransactionalEditBatch {
        expected_parent_digest: digest,
        operation_id: req.operation_id.clone(),
        ops: vec![TransactionalEditOp::RemoveNode {
            target_node_id: target.stable_id.clone(),
            expected_old_op: Some(target.op.clone()),
            rewire_consumers: rewires,
            remove_weight_ids,
            remove_state_ids: owned_state_ids,
        }],
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensvode_backend_core::ComputeBackend;
    use tensvode_core_dtype::DType;
    use tensvode_engine_registry::PortableScalarBackend;
    use tensvode_model_core::HybridSecurityModel;
    use tensvode_model_ir::{
        ComposeFamilyId, DimExpr, GraphSpec, MissingPolicy, NormStage, PosEncodingSpec, RegionKind,
        RegionSpec, RollbackStrategy, SemanticTag, StateKind, StateSpec, TV_COMPOSE_SCHEMA_V1,
        TokenSelector, VerifiedGraph, WeightProvenance, sha256_hex,
    };

    use crate::compiler::CompileOptions;
    use crate::hybrid_exec::{
        HybridCpuExecutor, HybridExecutionPlan, HybridRuntimeBindings, NodeOperatorOverride,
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

    fn dual_branch_graph(model: &HybridSecurityModel) -> VerifiedGraph {
        let h = model.config.hidden_dim;
        let v = model.config.vocab_size;
        let hp = hidden_port(h);
        let logit_p = PortSpec {
            dtype: DType::FP32,
            shape: vec![DimExpr::Static(v)],
            layout: "row_major".to_string(),
            device: "cpu".to_string(),
            semantic_tag: SemanticTag::Logits,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        };
        let tok_p = PortSpec {
            dtype: DType::INT32,
            shape: vec![DimExpr::Static(h)],
            layout: "row_major".to_string(),
            device: "cpu".to_string(),
            semantic_tag: SemanticTag::TokenIds,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        };
        let mk_w = |pid: &str, seed: &[u8]| WeightRef {
            param_id: pid.to_string(),
            artifact_sha256: sha256_hex(seed),
            tensor_key: format!("k.{pid}"),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "F32".to_string(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: true,
        };
        let spec = GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "a302-fixture".to_string(),
            hidden_dim: h,
            vocab_size: v,
            max_context_len: 1_048_576,
            inputs: BTreeMap::from([("token_ids".to_string(), tok_p)]),
            outputs: BTreeMap::from([
                ("lm_logits".to_string(), logit_p.clone()),
                ("aux_norm_out".to_string(), hp.clone()),
            ]),
            nodes: vec![
                NodeSpec {
                    stable_id: "embed".to_string(),
                    op: "Embedding".to_string(),
                    op_version: 1,
                    region_id: "main".to_string(),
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
                    stable_id: "attn.0".to_string(),
                    op: "TransformerLayer".to_string(),
                    op_version: 1,
                    region_id: "main".to_string(),
                    physical_layer: Some(0),
                    attrs: BTreeMap::new(),
                    inputs: vec!["h0".to_string()],
                    outputs: vec!["h_attn".to_string()],
                    output_ports: BTreeMap::from([("h_attn".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h0".to_string(), hp.clone())]),
                    params: vec!["attn.0.w".to_string()],
                    effects: vec![
                        "state_read:kv.0".to_string(),
                        "state_write:kv.0".to_string(),
                    ],
                },
                NodeSpec {
                    stable_id: "ffn.stateless".to_string(),
                    op: "SwiGluFfn".to_string(),
                    op_version: 1,
                    region_id: "main".to_string(),
                    physical_layer: Some(1),
                    attrs: BTreeMap::new(),
                    inputs: vec!["h_attn".to_string()],
                    outputs: vec!["h_main".to_string()],
                    output_ports: BTreeMap::from([("h_main".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h_attn".to_string(), hp.clone())]),
                    params: vec!["ffn.w".to_string()],
                    effects: Vec::new(),
                },
                NodeSpec {
                    stable_id: "side.unrelated".to_string(),
                    op: "RmsNorm".to_string(),
                    op_version: 1,
                    region_id: "side".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::new(),
                    inputs: vec!["h0".to_string()],
                    outputs: vec!["aux_norm_out".to_string()],
                    output_ports: BTreeMap::from([("aux_norm_out".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h0".to_string(), hp.clone())]),
                    params: vec!["side.w".to_string()],
                    effects: vec!["read_only".to_string()],
                },
                NodeSpec {
                    stable_id: "lm_head".to_string(),
                    op: "LmHead".to_string(),
                    op_version: 1,
                    region_id: "epilogue".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::new(),
                    inputs: vec!["h_main".to_string()],
                    outputs: vec!["lm_logits".to_string()],
                    output_ports: BTreeMap::from([("lm_logits".to_string(), logit_p)]),
                    input_ports: BTreeMap::from([("h_main".to_string(), hp)]),
                    params: vec!["lm.w".to_string()],
                    effects: vec!["read_only".to_string()],
                },
            ],
            regions: vec![
                RegionSpec {
                    region_id: "main".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec![
                        "embed".to_string(),
                        "attn.0".to_string(),
                        "ffn.stateless".to_string(),
                    ],
                    state_ids: vec!["kv.0".to_string()],
                },
                RegionSpec {
                    region_id: "side".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["side.unrelated".to_string()],
                    state_ids: Vec::new(),
                },
                RegionSpec {
                    region_id: "epilogue".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["lm_head".to_string()],
                    state_ids: Vec::new(),
                },
            ],
            states: vec![StateSpec {
                state_id: "kv.0".to_string(),
                kind: StateKind::FullKv,
                slot_index: 0,
                readers: vec!["attn.0".to_string()],
                writers: vec!["attn.0".to_string()],
                rollback_strategy: RollbackStrategy::SnapshotRestore,
            }],
            weights: vec![
                mk_w("embed.w", b"e"),
                mk_w("attn.0.w", b"a"),
                mk_w("ffn.w", b"f"),
                mk_w("side.w", b"s"),
                mk_w("lm.w", b"l"),
            ],
            observers: Vec::new(),
            source_digests: BTreeMap::from([("base_content_sha256".to_string(), sha256_hex(b"m"))]),
        };
        VerifiedGraph::verify_and_seal(spec).unwrap()
    }

    #[test]
    fn t_a3_02_pos() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
        let registry = OpRegistry::default_catalog();
        let base_v = dual_branch_graph(&model);
        let orig_digest = base_v.semantic_digest().to_string();
        let hp = hidden_port(model.config.hidden_dim);

        // Execute baseline for reference comparisons.
        let run_graph = |v: &VerifiedGraph, ovs: BTreeMap<String, NodeOperatorOverride>| {
            let mut b = HybridRuntimeBindings::native_all_for_graph(v.spec());
            for (k, o) in &ovs {
                b.edited_operators.insert(k.clone(), o.clone());
                b.edited_node_ids.insert(k.clone());
            }
            let plan =
                HybridExecutionPlan::compile(v, None, &CompileOptions::default(), &registry, &b)
                    .unwrap();
            let mut exec = HybridCpuExecutor::new(
                v.clone(),
                plan,
                ovs,
                Arc::clone(&model),
                Arc::clone(&backend),
            );
            exec.execute_step(&[2, 5]).unwrap()
        };
        let base_out = run_graph(&base_v, BTreeMap::new());

        // 1. `attach` read-only observer leaves main-chain output bit-identical; `detach` restores!
        let mut editor = TransactionalGraphEditor::new(base_v.clone());
        attach_read_only_observer(
            &mut editor,
            &AttachObserverRequest {
                operation_id: "attach-obs-1".to_string(),
                observer_node_id: "obs.tap0".to_string(),
                source_value: "h_main".to_string(),
                region_id: "side".to_string(),
                observer_spec: Some(ObserverSpec {
                    id: "spec.tap0".to_string(),
                    site_selector: "layer.1.ffn.out".to_string(),
                    port: "h_main".to_string(),
                    channels: Vec::new(),
                    token_selector: TokenSelector::LastValid,
                    dtype: DType::FP32,
                    retention: "step".to_string(),
                    max_single_bytes: 1024,
                    max_total_bytes: 4096,
                    on_missing: MissingPolicy::Error,
                }),
            },
        )
        .unwrap();
        let obs_out = run_graph(editor.current_graph(), BTreeMap::new());
        assert_eq!(obs_out.logits, base_out.logits);
        assert_eq!(
            obs_out.named_outputs.get("aux_norm_out"),
            base_out.named_outputs.get("aux_norm_out")
        );

        detach_observer(
            &mut editor,
            &DetachObserverRequest {
                operation_id: "detach-obs-1".to_string(),
                observer_node_id: "obs.tap0".to_string(),
                observer_spec_id: Some("spec.tap0".to_string()),
            },
        )
        .unwrap();
        assert_eq!(editor.current_digest(), orig_digest);
        assert!(editor.current_graph().spec().observers.is_empty());

        // 2. `insert_after`: rewire ONLY `attn.0`, leaving `side.unrelated` wired to `h0`!
        let mut editor_ins = TransactionalGraphEditor::new(base_v.clone());
        insert_after(
            &mut editor_ins,
            &InsertAfterRequest {
                operation_id: "ins-after-embed".to_string(),
                anchor_node_id: "embed".to_string(),
                anchor_output_value: "h0".to_string(),
                inserted_node: NodeSpec {
                    stable_id: "norm.only_main".to_string(),
                    op: "RmsNorm".to_string(),
                    op_version: 1,
                    region_id: "main".to_string(),
                    physical_layer: Some(0),
                    attrs: BTreeMap::new(),
                    inputs: vec!["h0".to_string()],
                    outputs: vec!["h0_main".to_string()],
                    output_ports: BTreeMap::from([("h0_main".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h0".to_string(), hp.clone())]),
                    params: Vec::new(),
                    effects: Vec::new(),
                },
                target_consumers: vec!["attn.0".to_string()],
                new_weights: Vec::new(),
            },
        )
        .unwrap();
        let attn_in = &editor_ins
            .current_graph()
            .spec()
            .nodes
            .iter()
            .find(|n| n.stable_id == "attn.0")
            .unwrap()
            .inputs;
        let side_in = &editor_ins
            .current_graph()
            .spec()
            .nodes
            .iter()
            .find(|n| n.stable_id == "side.unrelated")
            .unwrap()
            .inputs;
        assert_eq!(attn_in, &vec!["h0_main".to_string()]);
        assert_eq!(side_in, &vec!["h0".to_string()]);

        // 3. `replace` with nonzero positive control changes target consumers (`lm_logits`)
        //    while leaving unrelated branch (`aux_norm_out`) bit-identical!
        let mut editor_rep = TransactionalGraphEditor::new(base_v.clone());
        let mut repl_ffn = base_v
            .spec()
            .nodes
            .iter()
            .find(|n| n.stable_id == "ffn.stateless")
            .unwrap()
            .clone();
        repl_ffn
            .attrs
            .insert("variant".to_string(), "perturbed".to_string());
        replace_node(
            &mut editor_rep,
            &ReplaceNodeRequest {
                operation_id: "rep-ffn".to_string(),
                target_node_id: "ffn.stateless".to_string(),
                expected_old_op: Some("SwiGluFfn".to_string()),
                replacement: repl_ffn,
                target_consumers: Vec::new(),
                new_weights: Vec::new(),
                remove_weight_ids: Vec::new(),
            },
        )
        .unwrap();
        let rep_out = run_graph(
            editor_rep.current_graph(),
            BTreeMap::from([(
                "ffn.stateless".to_string(),
                NodeOperatorOverride::AffinePerturbation {
                    operator_id: "rep.ffn".to_string(),
                    scale: 1.0,
                    bias: 0.75,
                    param_digest: sha256_hex(b"rep-ffn"),
                },
            )]),
        );
        assert_ne!(rep_out.logits, base_out.logits);
        assert_eq!(
            rep_out.named_outputs.get("aux_norm_out"),
            base_out.named_outputs.get("aux_norm_out")
        );

        // 4. `branch`: parallel read-only named output branch does not alter main chain!
        let mut editor_br = TransactionalGraphEditor::new(base_v.clone());
        attach_parallel_branch(
            &mut editor_br,
            &AttachBranchRequest {
                operation_id: "attach-branch".to_string(),
                branch_node: NodeSpec {
                    stable_id: "branch.probe".to_string(),
                    op: "RmsNorm".to_string(),
                    op_version: 1,
                    region_id: "side".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::new(),
                    inputs: vec!["h_main".to_string()],
                    outputs: vec!["branch_scores".to_string()],
                    output_ports: BTreeMap::from([("branch_scores".to_string(), hp.clone())]),
                    input_ports: BTreeMap::from([("h_main".to_string(), hp.clone())]),
                    params: Vec::new(),
                    effects: vec!["read_only".to_string()],
                },
                output_name: "branch_scores".to_string(),
                output_port: hp,
                new_weights: Vec::new(),
            },
        )
        .unwrap();
        let br_out = run_graph(editor_br.current_graph(), BTreeMap::new());
        assert_eq!(br_out.logits, base_out.logits);
        assert!(br_out.named_outputs.contains_key("branch_scores"));

        // 5. `bypass`: stateless bypass succeeds with `Stateless`; stateful bypass succeeds with
        //    `ColdReplayFromSnapshot` and `ExplicitTransform`!
        let mut editor_bp1 = TransactionalGraphEditor::new(base_v.clone());
        bypass_node(
            &mut editor_bp1,
            &BypassNodeRequest {
                operation_id: "bypass-stateless".to_string(),
                target_node_id: "ffn.stateless".to_string(),
                bypass_source_value: "h_attn".to_string(),
                target_consumers: vec!["lm_head".to_string()],
                strategy: StateMigrationStrategy::Stateless,
            },
        )
        .unwrap();
        assert!(
            !editor_bp1
                .current_graph()
                .spec()
                .nodes
                .iter()
                .any(|n| n.stable_id == "ffn.stateless")
        );

        let mut editor_bp2 = TransactionalGraphEditor::new(base_v.clone());
        bypass_node(
            &mut editor_bp2,
            &BypassNodeRequest {
                operation_id: "bypass-stateful-cold".to_string(),
                target_node_id: "attn.0".to_string(),
                bypass_source_value: "h0".to_string(),
                target_consumers: vec!["ffn.stateless".to_string()],
                strategy: StateMigrationStrategy::ColdReplayFromSnapshot {
                    snapshot_digest: sha256_hex(b"snap-0"),
                },
            },
        )
        .unwrap();
        assert!(
            !editor_bp2
                .current_graph()
                .spec()
                .nodes
                .iter()
                .any(|n| n.stable_id == "attn.0")
        );

        let mut editor_bp3 = TransactionalGraphEditor::new(base_v);
        bypass_node(
            &mut editor_bp3,
            &BypassNodeRequest {
                operation_id: "bypass-stateful-xform".to_string(),
                target_node_id: "attn.0".to_string(),
                bypass_source_value: "h0".to_string(),
                target_consumers: vec!["ffn.stateless".to_string()],
                strategy: StateMigrationStrategy::ExplicitTransform {
                    transform_id: "kv0-zero-migrate".to_string(),
                    covered_state_ids: vec!["kv.0".to_string()],
                },
            },
        )
        .unwrap();
        assert!(editor_bp3.current_graph().spec().states.is_empty());
    }

    #[test]
    fn t_a3_02_neg() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let base_v = dual_branch_graph(&model);
        let orig_digest = base_v.semantic_digest().to_string();
        let mut editor = TransactionalGraphEditor::new(base_v);

        // 1. Stateful bypass WITHOUT a migration plan (`Stateless`) strictly REJECTED!
        assert_eq!(
            bypass_node(
                &mut editor,
                &BypassNodeRequest {
                    operation_id: "bad-stateful-bypass".to_string(),
                    target_node_id: "attn.0".to_string(),
                    bypass_source_value: "h0".to_string(),
                    target_consumers: vec!["ffn.stateless".to_string()],
                    strategy: StateMigrationStrategy::Stateless,
                }
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert_eq!(editor.current_digest(), orig_digest);

        // 2. Stateful bypass with ExplicitTransform missing a written state slot REJECTED!
        assert_eq!(
            bypass_node(
                &mut editor,
                &BypassNodeRequest {
                    operation_id: "incomplete-xform-bypass".to_string(),
                    target_node_id: "attn.0".to_string(),
                    bypass_source_value: "h0".to_string(),
                    target_consumers: vec!["ffn.stateless".to_string()],
                    strategy: StateMigrationStrategy::ExplicitTransform {
                        transform_id: "partial".to_string(),
                        covered_state_ids: Vec::new(),
                    },
                }
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        // 3. Bypass with missing / non-existent consumer REJECTED!
        assert_eq!(
            bypass_node(
                &mut editor,
                &BypassNodeRequest {
                    operation_id: "missing-consumer-bypass".to_string(),
                    target_node_id: "ffn.stateless".to_string(),
                    bypass_source_value: "h_attn".to_string(),
                    target_consumers: vec!["ghost_consumer".to_string()],
                    strategy: StateMigrationStrategy::Stateless,
                }
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );

        // 4. Bypass with empty consumers REJECTED!
        assert_eq!(
            bypass_node(
                &mut editor,
                &BypassNodeRequest {
                    operation_id: "empty-consumer-bypass".to_string(),
                    target_node_id: "ffn.stateless".to_string(),
                    bypass_source_value: "h_attn".to_string(),
                    target_consumers: Vec::new(),
                    strategy: StateMigrationStrategy::Stateless,
                }
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );

        // 5. Detaching a non-observer main-chain compute node REJECTED!
        assert_eq!(
            detach_observer(
                &mut editor,
                &DetachObserverRequest {
                    operation_id: "bad-detach".to_string(),
                    observer_node_id: "ffn.stateless".to_string(),
                    observer_spec_id: None,
                }
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert_eq!(editor.current_digest(), orig_digest);
    }
}
