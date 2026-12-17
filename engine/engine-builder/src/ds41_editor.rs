//! DeepSeek-V4.1 Transactional Component Editor (`Workspace -> Draft -> Checked (--dry-run) ->
//! Committed (--expect-revision CAS) -> Undo`) supporting all 15 DS.4 primitives addressed strictly
//! by stable logical `origin_id` (`Q67`, `Q73`, `DS.4`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::DS41_SWIGLU_LIMIT;
use tensvode_quant_pack::Digest;

use crate::ds41_attend::{Ds41CrossLayerEdgeKind, ds41_canonical_cross_layer_edges};
use crate::ds41_editor_schema::validate_safe_rel_ref;
pub use crate::ds41_editor_schema::{
    DS41_BACKBONE_EXPERTS, DS41_BACKBONE_LAYERS, DS41_BACKBONE_MIN_SURVIVING,
    DS41_EXPERT_HIDDEN_DIM, DS41_EXPERT_INTERMEDIATE_DIM, DS41_MTP_MIN_SURVIVING,
    DS41_ROUTED_PROJECTION_COUNT, DS41_TOTAL_ROUTED_SCALARS, DS41_TOTAL_SCHEMA_KEYS,
    DonorExpertPayload, Ds41EditOp, Ds41EditPatch, Ds41Inventory, EditEdgeKind, EditProjectionRole,
    EditRequirements, RebindConsumerSpec, ResidencyTarget, ResidencyTier, RouterPolicy,
    SpliceAction, canonical_engram_digests,
};

/// Reserved pseudo-ID representing a layer's shared expert (pruning/masking strictly forbidden).
pub const SHARED_EXPERT_SENTINEL_ORIGIN_ID: u32 = u32::MAX;

/// Lifecycle state of an edit transaction (`Workspace -> Draft -> Checked -> Committed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditTransactionPhase {
    Workspace,
    Draft,
    Checked,
    Committed,
}

/// Physical + logical state of one routed expert addressed by immutable logical `origin_id`.
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalExpertRecord {
    pub origin_id: u32,
    pub intermediate_dim: usize,
    pub hidden_dim: usize,
    pub group_size: usize,
    pub swiglu_limit: f32,
    pub shard_rel_path: String,
    pub alignment_bytes: u64,
    pub format_key: String,
    pub projection_format_keys: BTreeMap<EditProjectionRole, String>,
    pub alive: bool,
    pub pruned: bool,
    pub kept_channels: Vec<usize>,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub router_row: Vec<f32>,
    pub router_bias: f32,
    pub router_bias_vl: f32,
    pub merged_adapters: Vec<String>,
}

impl LogicalExpertRecord {
    /// Effective format key for `role`, honoring per-projection overrides from `set_variant`.
    #[must_use]
    pub fn format_key_for(&self, role: EditProjectionRole) -> &str {
        self.projection_format_keys
            .get(&role)
            .map(String::as_str)
            .unwrap_or(&self.format_key)
    }

    /// Returns a deterministic SHA-256 digest of this expert's logical content (independent of
    /// physical storage slot!).
    #[must_use]
    pub fn logical_content_digest(&self) -> Digest {
        let mut buf = Vec::with_capacity(self.gate.len() + self.up.len() + self.down.len() + 160);
        buf.extend_from_slice(&self.origin_id.to_le_bytes());
        buf.extend_from_slice(&(self.intermediate_dim as u64).to_le_bytes());
        buf.extend_from_slice(&(self.hidden_dim as u64).to_le_bytes());
        buf.push(u8::from(self.alive));
        buf.push(u8::from(self.pruned));
        buf.extend_from_slice(self.format_key.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(self.projection_format_keys.len() as u64).to_le_bytes());
        for (&role, fk) in &self.projection_format_keys {
            buf.push(role as u8);
            buf.extend_from_slice(fk.as_bytes());
            buf.push(0);
        }
        buf.extend_from_slice(&(self.gate.len() as u64).to_le_bytes());
        buf.extend_from_slice(&self.gate);
        buf.extend_from_slice(&(self.up.len() as u64).to_le_bytes());
        buf.extend_from_slice(&self.up);
        buf.extend_from_slice(&(self.down.len() as u64).to_le_bytes());
        buf.extend_from_slice(&self.down);
        for &r in &self.router_row {
            buf.extend_from_slice(&r.to_bits().to_le_bytes());
        }
        buf.extend_from_slice(&self.router_bias.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.router_bias_vl.to_bits().to_le_bytes());
        Digest::hash_domain("ds41_expert_logical", &buf)
    }
}

/// Complete per-layer storage & logical index separating physical storage order from `origin_id`.
#[derive(Clone, Debug, PartialEq)]
pub struct EditableLayerState {
    pub layer_id: usize,
    pub is_mtp: bool,
    pub shared_expert_present: bool,
    /// Physical storage sequence of logical `origin_id`s in the shard (mutated by `reorder_storage`).
    pub physical_order: Vec<u32>,
    /// Logical addressing map `origin_id -> LogicalExpertRecord` (invariant under `reorder_storage`).
    pub experts: BTreeMap<u32, LogicalExpertRecord>,
}

impl EditableLayerState {
    #[must_use]
    pub fn surviving_expert_count(&self) -> usize {
        self.experts
            .values()
            .filter(|e| e.alive && !e.pruned)
            .count()
    }

    /// Physical shard bytes assembled strictly in `self.physical_order`.
    #[must_use]
    pub fn assemble_physical_shard_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        for &oid in &self.physical_order {
            if let Some(exp) = self.experts.get(&oid)
                && !exp.pruned
            {
                buf.extend_from_slice(&exp.gate);
                buf.extend_from_slice(&exp.up);
                buf.extend_from_slice(&exp.down);
            }
        }
        buf
    }
}

/// Cross-layer dependency edge entry tracked inside [`Ds41EditWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkspaceCrossLayerEdge {
    pub kind: EditEdgeKind,
    pub source_layer: usize,
    pub consumer_layer: usize,
}

/// Engram table binding record (`L1` / `L14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTableBinding {
    pub layer: usize,
    pub table_ref: String,
    pub primes_sha256: String,
    pub multipliers_sha256: String,
    pub page_bytes: u64,
}

/// Attached DSpark/MTP draft metadata record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachedDraftBinding {
    pub draft_ref: String,
    pub target_layers: Vec<usize>,
    pub block_size: usize,
    pub noise_token_id: u32,
}

/// Immutable snapshot of workspace state for exact inverse `--undo` restoration.
#[derive(Clone, Debug, PartialEq)]
struct WorkspaceStateSnapshot {
    layers: BTreeMap<usize, EditableLayerState>,
    cross_layer_edges: Vec<WorkspaceCrossLayerEdge>,
    engram_bindings: BTreeMap<usize, EngramTableBinding>,
    attached_draft: Option<AttachedDraftBinding>,
    residency_map: BTreeMap<ResidencyTarget, ResidencyTier>,
    business_lora_ledger: Vec<String>,
    extracted_exports: BTreeMap<String, DonorExpertPayload>,
}

impl WorkspaceStateSnapshot {
    /// Deterministic canonical SHA-256 digest covering physical shard order, logical payloads,
    /// survival masks, edges, Engram bindings, draft attachment, residencies, and LoRA ledger.
    #[must_use]
    fn canonical_sha256(&self) -> Digest {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&(self.layers.len() as u64).to_le_bytes());
        for (&lid, layer) in &self.layers {
            buf.extend_from_slice(&(lid as u64).to_le_bytes());
            buf.push(u8::from(layer.is_mtp));
            buf.push(u8::from(layer.shared_expert_present));
            buf.extend_from_slice(&(layer.physical_order.len() as u64).to_le_bytes());
            for &oid in &layer.physical_order {
                buf.extend_from_slice(&oid.to_le_bytes());
            }
            buf.extend_from_slice(&(layer.experts.len() as u64).to_le_bytes());
            for (&oid, exp) in &layer.experts {
                buf.extend_from_slice(&oid.to_le_bytes());
                buf.extend_from_slice(exp.shard_rel_path.as_bytes());
                buf.push(0);
                buf.extend_from_slice(&exp.alignment_bytes.to_le_bytes());
                buf.extend_from_slice(&(exp.kept_channels.len() as u64).to_le_bytes());
                for &ch in &exp.kept_channels {
                    buf.extend_from_slice(&(ch as u64).to_le_bytes());
                }
                buf.extend_from_slice(exp.logical_content_digest().as_bytes());
                buf.extend_from_slice(&(exp.merged_adapters.len() as u64).to_le_bytes());
                for a in &exp.merged_adapters {
                    buf.extend_from_slice(a.as_bytes());
                    buf.push(0);
                }
            }
        }
        buf.extend_from_slice(&(self.cross_layer_edges.len() as u64).to_le_bytes());
        for e in &self.cross_layer_edges {
            buf.push(match e.kind {
                EditEdgeKind::CompressedKv => 0,
                EditEdgeKind::IndexerKey => 1,
                EditEdgeKind::CandidateMask => 2,
            });
            buf.extend_from_slice(&(e.source_layer as u64).to_le_bytes());
            buf.extend_from_slice(&(e.consumer_layer as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(self.engram_bindings.len() as u64).to_le_bytes());
        for (&l, b) in &self.engram_bindings {
            buf.extend_from_slice(&(l as u64).to_le_bytes());
            buf.extend_from_slice(b.table_ref.as_bytes());
            buf.push(0);
            buf.extend_from_slice(b.primes_sha256.as_bytes());
            buf.extend_from_slice(b.multipliers_sha256.as_bytes());
            buf.extend_from_slice(&b.page_bytes.to_le_bytes());
        }
        if let Some(ref d) = self.attached_draft {
            buf.push(1);
            buf.extend_from_slice(d.draft_ref.as_bytes());
            buf.push(0);
            for &tl in &d.target_layers {
                buf.extend_from_slice(&(tl as u64).to_le_bytes());
            }
            buf.extend_from_slice(&(d.block_size as u64).to_le_bytes());
            buf.extend_from_slice(&d.noise_token_id.to_le_bytes());
        } else {
            buf.push(0);
        }
        for (&tgt, &tier) in &self.residency_map {
            buf.push(tgt as u8);
            buf.push(tier as u8);
        }
        for entry in &self.business_lora_ledger {
            buf.extend_from_slice(entry.as_bytes());
            buf.push(0);
        }
        Digest::hash_domain("ds41_edit_workspace", &buf)
    }
}

/// Committed inverse patch record enabling exact `--undo N` SHA-256 restoration.
#[derive(Clone, Debug)]
struct UndoHistoryEntry {
    from_revision: u64,
    pre_commit_digest: Digest,
    pre_commit_state: WorkspaceStateSnapshot,
}

/// Staged draft (`Workspace -> Draft`).
#[derive(Clone, Debug)]
pub struct Ds41EditDraft {
    pub patch: Ds41EditPatch,
    pub phase: EditTransactionPhase,
}

/// Verified dry-run result (`Draft -> Checked`), holding pre-validated next state without mutating
/// the live workspace (`--dry-run`).
#[derive(Clone, Debug)]
pub struct Ds41CheckedPatch {
    pub patch: Ds41EditPatch,
    pub phase: EditTransactionPhase,
    pub base_revision: u64,
    pub pre_digest: Digest,
    pub post_digest: Digest,
    pub operations_checked: usize,
    next_state: WorkspaceStateSnapshot,
}

/// Commit receipt returned by [`Ds41EditWorkspace::commit_checked`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41CommitReceipt {
    pub old_revision: u64,
    pub new_revision: u64,
    pub pre_digest: Digest,
    pub post_digest: Digest,
    pub phase: EditTransactionPhase,
}

/// Transactional DeepSeek-V4.1 component workspace supporting `Workspace -> Draft -> Checked
/// (--dry-run) -> Committed (--expect-revision CAS) -> Undo` (`Q67`, `Q73`, `DS.4`).
#[derive(Clone, Debug)]
pub struct Ds41EditWorkspace {
    pub inventory: Ds41Inventory,
    revision: u64,
    state: WorkspaceStateSnapshot,
    donors: BTreeMap<String, DonorExpertPayload>,
    undo_stack: Vec<UndoHistoryEntry>,
}

impl Ds41EditWorkspace {
    /// Creates a compact or full 40-layer DS V4.1 workspace seeded with deterministic logical
    /// experts (`origin_id`s), canonical cross-layer attention edges, and `96,085`-key inventory.
    #[must_use]
    pub fn new_ds41_fixture(
        num_backbone_layers: usize,
        origin_ids_per_layer: &[u32],
        intermediate_dim: usize,
        hidden_dim: usize,
        group_size: usize,
    ) -> Self {
        let mut layers = BTreeMap::new();
        for l in 0..num_backbone_layers {
            let mut experts = BTreeMap::new();
            for &oid in origin_ids_per_layer {
                experts.insert(
                    oid,
                    LogicalExpertRecord {
                        origin_id: oid,
                        intermediate_dim,
                        hidden_dim,
                        group_size: group_size.max(1),
                        swiglu_limit: DS41_SWIGLU_LIMIT,
                        shard_rel_path: format!("weights/shard_l{l:02}.tvq"),
                        alignment_bytes: 4096,
                        format_key: "tv.ds_mxfp4_v1".to_string(),
                        projection_format_keys: BTreeMap::new(),
                        alive: true,
                        pruned: false,
                        kept_channels: (0..intermediate_dim).collect(),
                        gate: format!("L{l}-E{oid}-GATE").into_bytes(),
                        up: format!("L{l}-E{oid}-UP").into_bytes(),
                        down: format!("L{l}-E{oid}-DOWN").into_bytes(),
                        router_row: vec![(oid as f32) * 0.01; hidden_dim.min(16)],
                        router_bias: (oid as f32) * 0.001,
                        router_bias_vl: -(oid as f32) * 0.0005,
                        merged_adapters: Vec::new(),
                    },
                );
            }
            layers.insert(
                l,
                EditableLayerState {
                    layer_id: l,
                    is_mtp: false,
                    shared_expert_present: true,
                    physical_order: origin_ids_per_layer.to_vec(),
                    experts,
                },
            );
        }

        let cross_layer_edges = ds41_canonical_cross_layer_edges(num_backbone_layers)
            .into_iter()
            .map(|e| WorkspaceCrossLayerEdge {
                kind: match e.kind {
                    Ds41CrossLayerEdgeKind::CompressedKv => EditEdgeKind::CompressedKv,
                    Ds41CrossLayerEdgeKind::IndexerKey => EditEdgeKind::IndexerKey,
                    Ds41CrossLayerEdgeKind::CandidateMask => EditEdgeKind::CandidateMask,
                },
                source_layer: e.source_layer,
                consumer_layer: e.consumer_layer,
            })
            .collect();

        let residency_map = BTreeMap::from([
            (ResidencyTarget::Engram, ResidencyTier::Ssd),
            (ResidencyTarget::Routed, ResidencyTier::SsdExpertStream),
            (ResidencyTarget::Kv, ResidencyTier::Resident),
            (ResidencyTarget::Fixed, ResidencyTier::Resident),
        ]);

        Self {
            inventory: Ds41Inventory::canonical_1214(),
            revision: 0,
            state: WorkspaceStateSnapshot {
                layers,
                cross_layer_edges,
                engram_bindings: BTreeMap::new(),
                attached_draft: None,
                residency_map,
                business_lora_ledger: Vec::new(),
                extracted_exports: BTreeMap::new(),
            },
            donors: BTreeMap::new(),
            undo_stack: Vec::new(),
        }
    }

    /// Registers an external or extracted donor payload for `replace_expert` / `replace_projection`.
    pub fn register_donor(&mut self, donor: DonorExpertPayload) {
        self.donors.insert(donor.donor_ref.clone(), donor);
    }

    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    #[must_use]
    pub fn workspace_sha256(&self) -> Digest {
        self.state.canonical_sha256()
    }

    #[must_use]
    pub fn layer(&self, layer_id: usize) -> Option<&EditableLayerState> {
        self.state.layers.get(&layer_id)
    }

    #[must_use]
    pub fn expert(&self, layer_id: usize, origin_id: u32) -> Option<&LogicalExpertRecord> {
        self.state
            .layers
            .get(&layer_id)
            .and_then(|l| l.experts.get(&origin_id))
    }

    #[must_use]
    pub fn residency(&self, target: ResidencyTarget) -> Option<ResidencyTier> {
        self.state.residency_map.get(&target).copied()
    }

    #[must_use]
    pub fn business_lora_ledger(&self) -> &[String] {
        &self.state.business_lora_ledger
    }

    #[must_use]
    pub fn extracted_export(&self, out_ref: &str) -> Option<&DonorExpertPayload> {
        self.state.extracted_exports.get(out_ref)
    }

    /// Stage 1 (`Workspace -> Draft`): validates JSON/syntax and creates a draft.
    pub fn stage_draft(&self, patch: Ds41EditPatch) -> CoreResult<Ds41EditDraft> {
        patch.validate_syntax()?;
        Ok(Ds41EditDraft {
            patch,
            phase: EditTransactionPhase::Draft,
        })
    }

    /// Stage 2 (`Draft -> Checked`, `--dry-run`): validates EVERY operation and invariant on a
    /// cloned candidate state without mutating the live workspace!
    pub fn check_draft(&self, draft: &Ds41EditDraft) -> CoreResult<Ds41CheckedPatch> {
        if draft.phase != EditTransactionPhase::Draft {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Ds41EditWorkspace::check_draft",
                "expected Draft phase before check",
            ));
        }
        let patch = &draft.patch;
        patch.validate_syntax()?;
        let pre_digest = self.state.canonical_sha256();
        let mut next = self.state.clone();
        let mut donor_view = self.donors.clone();

        for op in &patch.operations {
            apply_single_op(
                &mut next,
                &mut donor_view,
                &self.undo_stack,
                op,
                patch.allow_requantize,
                &patch.require,
            )?;
        }

        // Verify post-patch global survival & shared expert invariants across every layer.
        for layer in next.layers.values() {
            let min_req = if layer.is_mtp {
                patch
                    .require
                    .mtp_top_k
                    .unwrap_or(DS41_MTP_MIN_SURVIVING)
                    .max(DS41_MTP_MIN_SURVIVING)
            } else {
                patch.require.top_k.max(DS41_BACKBONE_MIN_SURVIVING)
            };
            if layer.surviving_expert_count() < min_req {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "Ds41EditWorkspace::check_draft",
                    format!(
                        "layer {} surviving experts ({}) < required minimum ({min_req})",
                        layer.layer_id,
                        layer.surviving_expert_count()
                    ),
                ));
            }
            if (patch.require.shared > 0 || patch.require.preserve_shared_experts == Some(true))
                && !layer.shared_expert_present
            {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "Ds41EditWorkspace::check_draft",
                    format!("layer {} shared expert missing", layer.layer_id),
                ));
            }
        }

        let post_digest = next.canonical_sha256();
        Ok(Ds41CheckedPatch {
            patch: patch.clone(),
            phase: EditTransactionPhase::Checked,
            base_revision: self.revision,
            pre_digest,
            post_digest,
            operations_checked: patch.operations.len(),
            next_state: next,
        })
    }

    /// Stage 3 (`Checked -> Committed`, `--expect-revision` CAS): atomically commits if and only if
    /// `expected_revision == self.revision` AND `checked.base_revision == self.revision`; any stale
    /// revision fails with `QuantErrorCode::SnapshotLeaseConflict` (exit 64) and zero mutation!
    pub fn commit_checked(
        &mut self,
        checked: Ds41CheckedPatch,
        expected_revision: u64,
    ) -> CoreResult<Ds41CommitReceipt> {
        if checked.phase != EditTransactionPhase::Checked {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Ds41EditWorkspace::commit_checked",
                "only Checked patches may be committed",
            ));
        }
        if expected_revision != self.revision
            || checked.patch.expected_revision != self.revision
            || checked.base_revision != self.revision
        {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "Ds41EditWorkspace::commit_checked",
                format!(
                    "CAS revision mismatch: expected {}, patch declared {}, current workspace revision is {}",
                    expected_revision, checked.patch.expected_revision, self.revision
                ),
            ));
        }
        let pre_state = self.state.clone();
        let pre_digest = pre_state.canonical_sha256();
        let old_rev = self.revision;
        let new_rev = old_rev + 1;

        self.state = checked.next_state;
        // Register any newly extracted donors into workspace donor view.
        for (k, v) in &self.state.extracted_exports {
            self.donors.insert(k.clone(), v.clone());
        }
        self.revision = new_rev;
        self.undo_stack.push(UndoHistoryEntry {
            from_revision: old_rev,
            pre_commit_digest: pre_digest,
            pre_commit_state: pre_state,
        });

        Ok(Ds41CommitReceipt {
            old_revision: old_rev,
            new_revision: new_rev,
            pre_digest,
            post_digest: self.state.canonical_sha256(),
            phase: EditTransactionPhase::Committed,
        })
    }

    /// Stage 4 (`--undo N`): rolls back the last `steps` committed transactions via exact recorded
    /// inverse snapshots, proving 100% SHA-256 bit-exact restoration!
    pub fn undo(&mut self, steps: usize) -> CoreResult<Digest> {
        if steps == 0 || steps > self.undo_stack.len() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "Ds41EditWorkspace::undo",
                format!(
                    "cannot undo {steps} step(s) with undo stack depth {}",
                    self.undo_stack.len()
                ),
            ));
        }
        let mut last_entry = None;
        for _ in 0..steps {
            last_entry = self.undo_stack.pop();
        }
        let entry = last_entry.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "Ds41EditWorkspace::undo",
                "undo stack unexpectedly empty",
            )
        })?;
        self.state = entry.pre_commit_state;
        self.revision = entry.from_revision;
        let restored = self.state.canonical_sha256();
        if restored != entry.pre_commit_digest {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "Ds41EditWorkspace::undo",
                "restored workspace SHA-256 diverged from recorded pre-commit digest",
            ));
        }
        Ok(restored)
    }
}

fn apply_single_op(
    state: &mut WorkspaceStateSnapshot,
    donors: &mut BTreeMap<String, DonorExpertPayload>,
    undo_stack: &[UndoHistoryEntry],
    op: &Ds41EditOp,
    patch_allow_requantize: bool,
    require: &EditRequirements,
) -> CoreResult<()> {
    match op {
        Ds41EditOp::ReorderStorage {
            layer,
            swap_origin_ids,
            physical_order,
        } => {
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "reorder_storage",
                    format!("unknown layer {layer}"),
                )
            })?;
            match (swap_origin_ids, physical_order) {
                (Some([a, b]), None) => {
                    if a == b {
                        return Err(CoreError::quant(
                            QuantErrorCode::BlockGeometry,
                            "reorder_storage",
                            "swap_origin_ids must be distinct",
                        ));
                    }
                    let pa = l
                        .physical_order
                        .iter()
                        .position(|&x| x == *a)
                        .ok_or_else(|| {
                            CoreError::quant(
                                QuantErrorCode::ClosureIncomplete,
                                "reorder_storage",
                                format!("origin_id {a} not present on layer {layer}"),
                            )
                        })?;
                    let pb = l
                        .physical_order
                        .iter()
                        .position(|&x| x == *b)
                        .ok_or_else(|| {
                            CoreError::quant(
                                QuantErrorCode::ClosureIncomplete,
                                "reorder_storage",
                                format!("origin_id {b} not present on layer {layer}"),
                            )
                        })?;
                    l.physical_order.swap(pa, pb);
                }
                (None, Some(new_ord)) => {
                    let cur_set: BTreeSet<u32> = l.physical_order.iter().copied().collect();
                    let new_set: BTreeSet<u32> = new_ord.iter().copied().collect();
                    if new_ord.len() != l.physical_order.len() || cur_set != new_set {
                        return Err(CoreError::quant(
                            QuantErrorCode::ProjectionDesync,
                            "reorder_storage",
                            "physical_order must be an exact permutation of layer origin_ids",
                        ));
                    }
                    l.physical_order = new_ord.clone();
                }
                _ => {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "reorder_storage",
                        "specify exactly one of swap_origin_ids or physical_order",
                    ));
                }
            }
            Ok(())
        }
        Ds41EditOp::Relocate {
            layer,
            origin_ids,
            target_shard,
            alignment,
        } => {
            validate_safe_rel_ref(target_shard, "relocate.target_shard")?;
            let align = alignment.unwrap_or(4096);
            if !matches!(align, 64 | 4096 | 16384) {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "relocate",
                    format!("invalid alignment tier {align}"),
                ));
            }
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "relocate",
                    format!("unknown layer {layer}"),
                )
            })?;
            for &oid in origin_ids {
                let exp = l.experts.get_mut(&oid).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "relocate",
                        format!("unknown origin_id {oid} on layer {layer}"),
                    )
                })?;
                exp.shard_rel_path = target_shard.clone();
                exp.alignment_bytes = align;
            }
            Ok(())
        }
        Ds41EditOp::Extract {
            layer,
            origin_id,
            out,
            ..
        } => {
            validate_safe_rel_ref(out, "extract.out")?;
            let l = state.layers.get(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "extract",
                    format!("unknown layer {layer}"),
                )
            })?;
            let exp = l.experts.get(origin_id).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "extract",
                    format!("unknown origin_id {origin_id} on layer {layer}"),
                )
            })?;
            let donor = DonorExpertPayload {
                donor_ref: out.clone(),
                intermediate_dim: exp.intermediate_dim,
                hidden_dim: exp.hidden_dim,
                swiglu_limit: exp.swiglu_limit,
                gate: exp.gate.clone(),
                up: exp.up.clone(),
                down: exp.down.clone(),
                router_row: exp.router_row.clone(),
                router_bias: exp.router_bias,
                router_bias_vl: exp.router_bias_vl,
            };
            state.extracted_exports.insert(out.clone(), donor.clone());
            donors.insert(out.clone(), donor);
            Ok(())
        }
        Ds41EditOp::ReplaceExpert {
            layer,
            origin_id,
            donor,
            router_policy,
            projections,
        } => {
            validate_safe_rel_ref(donor, "replace_expert.donor")?;
            let proj_set: BTreeSet<EditProjectionRole> = projections.iter().copied().collect();
            if proj_set.len() != 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "replace_expert",
                    "replace_expert must cover all 3 projections [gate, up, down]",
                ));
            }
            let donor_pay = donors.get(donor).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_expert",
                    format!("donor `{donor}` not registered/found"),
                )
            })?;
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_expert",
                    format!("unknown layer {layer}"),
                )
            })?;
            let target = l.experts.get_mut(origin_id).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_expert",
                    format!("unknown logical origin_id {origin_id} on layer {layer}"),
                )
            })?;
            // Validate donor `[I, H]` and `swiglu_limit` compatibility!
            if donor_pay.intermediate_dim != target.intermediate_dim
                || donor_pay.hidden_dim != target.hidden_dim
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "replace_expert",
                    format!(
                        "donor [I={}, H={}] != target [I={}, H={}]",
                        donor_pay.intermediate_dim,
                        donor_pay.hidden_dim,
                        target.intermediate_dim,
                        target.hidden_dim
                    ),
                ));
            }
            if (donor_pay.swiglu_limit - target.swiglu_limit).abs() > 1e-6 {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "replace_expert",
                    format!(
                        "donor swiglu_limit {} != target {}",
                        donor_pay.swiglu_limit, target.swiglu_limit
                    ),
                ));
            }
            target.gate = donor_pay.gate.clone();
            target.up = donor_pay.up.clone();
            target.down = donor_pay.down.clone();
            if *router_policy == RouterPolicy::CopyDonorRowAndBias {
                target.router_row = donor_pay.router_row.clone();
                target.router_bias = donor_pay.router_bias;
                target.router_bias_vl = donor_pay.router_bias_vl;
            }
            Ok(())
        }
        Ds41EditOp::ReplaceProjection {
            layer,
            origin_id,
            projection,
            donor,
            coordinate_frame_verified,
            router_policy,
        } => {
            validate_safe_rel_ref(donor, "replace_projection.donor")?;
            if !*coordinate_frame_verified {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "replace_projection",
                    "single-projection replacement requires coordinate_frame_verified=true",
                ));
            }
            let donor_pay = donors.get(donor).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_projection",
                    format!("donor `{donor}` not found"),
                )
            })?;
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_projection",
                    format!("unknown layer {layer}"),
                )
            })?;
            let target = l.experts.get_mut(origin_id).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "replace_projection",
                    format!("unknown origin_id {origin_id}"),
                )
            })?;
            if donor_pay.intermediate_dim != target.intermediate_dim
                || donor_pay.hidden_dim != target.hidden_dim
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "replace_projection",
                    "donor projection dimensions mismatch target",
                ));
            }
            match projection {
                EditProjectionRole::Gate => target.gate = donor_pay.gate.clone(),
                EditProjectionRole::Up => target.up = donor_pay.up.clone(),
                EditProjectionRole::Down => target.down = donor_pay.down.clone(),
            }
            if *router_policy == Some(RouterPolicy::CopyDonorRowAndBias) {
                target.router_row = donor_pay.router_row.clone();
                target.router_bias = donor_pay.router_bias;
                target.router_bias_vl = donor_pay.router_bias_vl;
            }
            Ok(())
        }
        Ds41EditOp::Mask { layer, origin_ids } => {
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "mask",
                    format!("unknown layer {layer}"),
                )
            })?;
            for &oid in origin_ids {
                if oid == SHARED_EXPERT_SENTINEL_ORIGIN_ID {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "mask",
                        "masking shared experts is strictly forbidden",
                    ));
                }
                let exp = l.experts.get_mut(&oid).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "mask",
                        format!("unknown origin_id {oid}"),
                    )
                })?;
                exp.alive = false;
            }
            Ok(())
        }
        Ds41EditOp::Prune {
            layer, origin_ids, ..
        } => {
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "prune",
                    format!("unknown layer {layer}"),
                )
            })?;
            for &oid in origin_ids {
                if oid == SHARED_EXPERT_SENTINEL_ORIGIN_ID {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "prune",
                        "pruning shared experts is strictly forbidden",
                    ));
                }
                let exp = l.experts.get_mut(&oid).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "prune",
                        format!("unknown origin_id {oid}"),
                    )
                })?;
                exp.alive = false;
                exp.pruned = true;
                exp.gate.clear();
                exp.up.clear();
                exp.down.clear();
            }
            let min_surv = if l.is_mtp {
                require
                    .mtp_top_k
                    .unwrap_or(DS41_MTP_MIN_SURVIVING)
                    .max(DS41_MTP_MIN_SURVIVING)
            } else {
                require.top_k.max(DS41_BACKBONE_MIN_SURVIVING)
            };
            if l.surviving_expert_count() < min_surv {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "prune",
                    format!(
                        "prune leaves {} surviving experts < required minimum {min_surv} on layer {layer}",
                        l.surviving_expert_count()
                    ),
                ));
            }
            Ok(())
        }
        Ds41EditOp::Restore {
            layer,
            origin_ids,
            from_revision,
        } => {
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "restore",
                    format!("unknown layer {layer}"),
                )
            })?;
            for &oid in origin_ids {
                if let Some(rev) = from_revision
                    && let Some(hist) = undo_stack.iter().find(|h| h.from_revision == *rev)
                    && let Some(orig_exp) = hist
                        .pre_commit_state
                        .layers
                        .get(layer)
                        .and_then(|hl| hl.experts.get(&oid))
                {
                    l.experts.insert(oid, orig_exp.clone());
                    continue;
                }
                let exp = l.experts.get_mut(&oid).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "restore",
                        format!("unknown origin_id {oid}"),
                    )
                })?;
                if exp.pruned && exp.gate.is_empty() && exp.up.is_empty() && exp.down.is_empty() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "restore",
                        format!(
                            "pruned origin_id {oid} on layer {layer} has dropped payloads and requires a valid from_revision in undo history"
                        ),
                    ));
                }
                exp.alive = true;
                exp.pruned = false;
            }
            Ok(())
        }
        Ds41EditOp::SliceChannels {
            layer,
            origin_id,
            kept_channels,
            projections,
            kept_gate,
            kept_up,
            kept_down,
            allow_requantize,
            ..
        } => {
            let proj_set: BTreeSet<EditProjectionRole> = projections.iter().copied().collect();
            if proj_set.len() != 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "slice_channels",
                    "slice_channels MUST synchronize identical sequence S across all 3 projections [gate, up, down]",
                ));
            }
            if let Some(kg) = kept_gate
                && kg != kept_channels
            {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "slice_channels",
                    "kept_gate channel sequence diverges from kept_channels",
                ));
            }
            if let Some(ku) = kept_up
                && ku != kept_channels
            {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "slice_channels",
                    "kept_up channel sequence diverges from kept_channels",
                ));
            }
            if let Some(kd) = kept_down
                && kd != kept_channels
            {
                return Err(CoreError::quant(
                    QuantErrorCode::ProjectionDesync,
                    "slice_channels",
                    "kept_down channel sequence diverges from kept_channels",
                ));
            }
            if kept_channels.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "slice_channels",
                    "kept_channels must be non-empty",
                ));
            }
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "slice_channels",
                    format!("unknown layer {layer}"),
                )
            })?;
            let exp = l.experts.get_mut(origin_id).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "slice_channels",
                    format!("unknown origin_id {origin_id}"),
                )
            })?;
            let mut seen = BTreeSet::new();
            for &ch in kept_channels {
                if ch >= exp.intermediate_dim || !seen.insert(ch) {
                    return Err(CoreError::quant(
                        QuantErrorCode::ProjectionDesync,
                        "slice_channels",
                        format!("invalid or duplicate channel {ch}"),
                    ));
                }
            }
            // Check whether slicing splits a K-axis quant group boundary on `down`.
            let splits_group = !is_group_aligned_sequence(kept_channels, exp.group_size);
            let authorized = allow_requantize.unwrap_or(patch_allow_requantize);
            if splits_group && !authorized {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "slice_channels",
                    format!(
                        "slice_channels splits quant group_size={} without allow_requantize=true",
                        exp.group_size
                    ),
                ));
            }
            exp.kept_channels = kept_channels.clone();
            exp.intermediate_dim = kept_channels.len();
            Ok(())
        }
        Ds41EditOp::MergeAdapter {
            layer,
            origin_id,
            adapter_ref,
            rank,
            alpha,
            allow_requantize,
            preserve_business_lora_ledger,
            ..
        } => {
            validate_safe_rel_ref(adapter_ref, "merge_adapter.adapter_ref")?;
            if *rank == 0 || !alpha.is_finite() || *alpha <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "merge_adapter",
                    "rank must be >= 1 and alpha must be positive finite",
                ));
            }
            let authorized = allow_requantize.unwrap_or(patch_allow_requantize);
            if !authorized {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "merge_adapter",
                    "merging adapter into quantized weight requires allow_requantize=true",
                ));
            }
            let l = state.layers.get_mut(layer).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "merge_adapter",
                    format!("unknown layer {layer}"),
                )
            })?;
            if let Some(oid) = origin_id {
                let exp = l.experts.get_mut(oid).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "merge_adapter",
                        format!("unknown origin_id {oid}"),
                    )
                })?;
                exp.merged_adapters.push(adapter_ref.clone());
            }
            if preserve_business_lora_ledger.unwrap_or(true) {
                state
                    .business_lora_ledger
                    .push(format!("layer={layer}:adapter={adapter_ref}:rank={rank}"));
            }
            Ok(())
        }
        Ds41EditOp::SpliceLayer {
            action,
            layer,
            target_layer,
            donor_layer,
            rebind_consumers,
        } => {
            if let Some(donor_ref) = donor_layer {
                validate_safe_rel_ref(donor_ref, "splice_layer.donor_layer")?;
            }
            if *action == SpliceAction::Insert {
                let dst = target_layer.unwrap_or(*layer);
                if state.layers.contains_key(&dst) {
                    return Err(CoreError::quant(
                        QuantErrorCode::SnapshotLeaseConflict,
                        "splice_layer",
                        format!("cannot insert layer {dst}: layer already exists"),
                    ));
                }
                let template = state
                    .layers
                    .get(layer)
                    .or_else(|| state.layers.values().next())
                    .ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "splice_layer",
                            "workspace has no template layer for insert",
                        )
                    })?
                    .clone();
                let shard_tag = donor_layer
                    .clone()
                    .unwrap_or_else(|| format!("weights/inserted_l{dst:02}.tvq"));
                let mut inserted = template;
                inserted.layer_id = dst;
                for exp in inserted.experts.values_mut() {
                    exp.shard_rel_path = shard_tag.clone();
                }
                state.layers.insert(dst, inserted);
                return Ok(());
            }

            if !state.layers.contains_key(layer) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "splice_layer",
                    format!("unknown layer {layer}"),
                ));
            }
            if *action == SpliceAction::Remove && !require.allow_dangling_edges {
                if *layer == 1 || *layer == 14 || state.engram_bindings.contains_key(layer) {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "splice_layer",
                        format!(
                            "removing Engram host layer {layer} breaks L1/L14 Engram topology without allow_dangling_edges=true"
                        ),
                    ));
                }
                let is_draft_target = state
                    .attached_draft
                    .as_ref()
                    .is_some_and(|d| d.target_layers.contains(layer));
                if (37..=39).contains(layer) || is_draft_target {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "splice_layer",
                        format!(
                            "removing DSpark/HC collapse target layer {layer} breaks L37..=39 topology without allow_dangling_edges=true"
                        ),
                    ));
                }
            }

            // Check every cross-layer edge whose source is `*layer`.
            let impacted: Vec<WorkspaceCrossLayerEdge> = state
                .cross_layer_edges
                .iter()
                .copied()
                .filter(|e| e.source_layer == *layer)
                .collect();
            if !impacted.is_empty() && !require.allow_dangling_edges {
                for edge in &impacted {
                    let rebound = rebind_consumers.iter().find(|r| {
                        r.edge_kind == edge.kind && r.consumer_layer == edge.consumer_layer
                    });
                    match rebound {
                        None => {
                            return Err(CoreError::quant(
                                QuantErrorCode::ClosureIncomplete,
                                "splice_layer",
                                format!(
                                    "splicing source layer {layer} breaks {:?} edge to consumer layer {} without rebind_consumers",
                                    edge.kind, edge.consumer_layer
                                ),
                            ));
                        }
                        Some(rb) => {
                            if rb.new_source_layer == *layer
                                || !state.layers.contains_key(&rb.new_source_layer)
                                || rb.new_source_layer >= rb.consumer_layer
                                || rb.new_source_layer < 2
                            {
                                return Err(CoreError::quant(
                                    QuantErrorCode::ClosureIncomplete,
                                    "splice_layer",
                                    format!(
                                        "invalid or non-causal rebind new_source_layer {} for consumer {} (must exist, be >= 2, and strictly precede consumer)",
                                        rb.new_source_layer, rb.consumer_layer
                                    ),
                                ));
                            }
                        }
                    }
                }
                // Apply validated consumer rebindings!
                for edge in &mut state.cross_layer_edges {
                    if edge.source_layer == *layer
                        && let Some(rb) = rebind_consumers.iter().find(|r| {
                            r.edge_kind == edge.kind && r.consumer_layer == edge.consumer_layer
                        })
                    {
                        edge.source_layer = rb.new_source_layer;
                    }
                }
            }
            if *action == SpliceAction::Remove {
                state.layers.remove(layer);
                state
                    .cross_layer_edges
                    .retain(|e| e.consumer_layer != *layer && e.source_layer != *layer);
            } else if *action == SpliceAction::Move {
                let dst = target_layer.ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "splice_layer",
                        "move action requires target_layer",
                    )
                })?;
                if dst == *layer || state.layers.contains_key(&dst) {
                    return Err(CoreError::quant(
                        QuantErrorCode::SnapshotLeaseConflict,
                        "splice_layer",
                        format!(
                            "cannot move layer {layer} onto occupied or identical target_layer {dst}"
                        ),
                    ));
                }
                if !require.allow_dangling_edges {
                    for edge in &state.cross_layer_edges {
                        if edge.consumer_layer == *layer && edge.source_layer >= dst {
                            return Err(CoreError::quant(
                                QuantErrorCode::ClosureIncomplete,
                                "splice_layer",
                                format!(
                                    "moving consumer layer {layer} to {dst} breaks causal edge from source {}",
                                    edge.source_layer
                                ),
                            ));
                        }
                    }
                }
                if let Some(mut moved) = state.layers.remove(layer) {
                    moved.layer_id = dst;
                    state.layers.insert(dst, moved);
                }
                for edge in &mut state.cross_layer_edges {
                    if edge.consumer_layer == *layer {
                        edge.consumer_layer = dst;
                    }
                }
            } else if *action == SpliceAction::Replace
                && let Some(donor_ref) = donor_layer
                && let Some(l) = state.layers.get_mut(layer)
            {
                for exp in l.experts.values_mut() {
                    exp.shard_rel_path = donor_ref.clone();
                }
            }
            Ok(())
        }
        Ds41EditOp::BindTable {
            layer,
            table_ref,
            primes_sha256,
            multipliers_sha256,
            page_bytes,
            ..
        } => {
            validate_safe_rel_ref(table_ref, "bind_table.table_ref")?;
            if !state.layers.contains_key(layer) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "bind_table",
                    format!("cannot bind Engram table onto absent layer {layer}"),
                ));
            }
            let (exp_p, exp_m) = canonical_engram_digests(*layer)?;
            if primes_sha256 != &exp_p || multipliers_sha256 != &exp_m {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "bind_table",
                    format!("Engram primes/multipliers SHA-256 mismatch on layer {layer}"),
                ));
            }
            let pb = page_bytes.unwrap_or(16384);
            if !matches!(pb, 4096 | 16384) {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "bind_table",
                    format!("unsupported Engram page_bytes {pb}"),
                ));
            }
            state.engram_bindings.insert(
                *layer,
                EngramTableBinding {
                    layer: *layer,
                    table_ref: table_ref.clone(),
                    primes_sha256: primes_sha256.clone(),
                    multipliers_sha256: multipliers_sha256.clone(),
                    page_bytes: pb,
                },
            );
            Ok(())
        }
        Ds41EditOp::AttachDraft {
            draft_ref,
            target_layers,
            block_size,
            noise_token_id,
        } => {
            validate_safe_rel_ref(draft_ref, "attach_draft.draft_ref")?;
            if target_layers.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "attach_draft",
                    "target_layers must be non-empty",
                ));
            }
            for &tl in target_layers {
                if !state.layers.contains_key(&tl) {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "attach_draft",
                        format!("draft target_layer {tl} does not exist in workspace"),
                    ));
                }
            }
            state.attached_draft = Some(AttachedDraftBinding {
                draft_ref: draft_ref.clone(),
                target_layers: target_layers.clone(),
                block_size: block_size.unwrap_or(5),
                noise_token_id: noise_token_id.unwrap_or(128_799),
            });
            Ok(())
        }
        Ds41EditOp::SetVariant {
            layer,
            origin_id,
            projections,
            format_key,
            allow_requantize,
            ..
        } => {
            if format_key.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "set_variant",
                    "format_key cannot be empty",
                ));
            }
            if let Some(projs) = projections
                && projs.is_empty()
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "set_variant",
                    "projections list cannot be empty when specified",
                ));
            }
            let authorized = allow_requantize.unwrap_or(patch_allow_requantize);
            if !authorized {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "set_variant",
                    "changing quantized format_key requires allow_requantize=true",
                ));
            }
            let proj_set: Option<BTreeSet<EditProjectionRole>> =
                projections.as_ref().map(|p| p.iter().copied().collect());
            for (&lid, l) in &mut state.layers {
                if layer.is_some_and(|want| want != lid) {
                    continue;
                }
                for (&oid, exp) in &mut l.experts {
                    if origin_id.is_some_and(|want| want != oid) {
                        continue;
                    }
                    match &proj_set {
                        None => {
                            exp.format_key = format_key.clone();
                            exp.projection_format_keys.clear();
                        }
                        Some(roles) => {
                            for &role in roles {
                                exp.projection_format_keys.insert(role, format_key.clone());
                            }
                            if roles.len() == 3 {
                                exp.format_key = format_key.clone();
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Ds41EditOp::SetResidency {
            target,
            residency,
            engram_page_bytes,
            ..
        } => {
            if let Some(pb) = engram_page_bytes
                && !matches!(pb, 4096 | 16384)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "set_residency",
                    format!("engram_page_bytes must be 4096 or 16384, got {pb}"),
                ));
            }
            state.residency_map.insert(*target, *residency);
            Ok(())
        }
    }
}

fn is_group_aligned_sequence(channels: &[usize], group_size: usize) -> bool {
    if group_size <= 1 {
        return true;
    }
    if !channels.len().is_multiple_of(group_size) {
        return false;
    }
    for chunk in channels.chunks_exact(group_size) {
        let base = chunk[0];
        if !base.is_multiple_of(group_size) {
            return false;
        }
        for (i, &ch) in chunk.iter().enumerate() {
            if ch != base + i {
                return false;
            }
        }
    }
    true
}
