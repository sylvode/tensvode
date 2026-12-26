//! Canonical `ParamCatalog` constructed strictly AFTER `ParamAliasTable` canonicalization
//! (`D11`, `§7.2`, `V03`): validates canonical `ParamId`, transposed 2D tied-head views,
//! independent clones, freeze conflicts, orphan aliases, checked `u64` shard ranges, owner rank
//! assignment, and frozen SHA-256 digests.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_autodiff_tape::{ParamAliasTable, ParamOwnership};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_ir::{is_valid_lower_sha256, sha256_hex};

use crate::admission::{TensorStoragePrecheckSpec, validate_tensor_shape_and_offset};

/// Layout coordinate mapping between a logical alias view and its canonical physical storage (`§6.2`, `V03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AliasLayoutTransform {
    /// Logical view has identical flat memory coordinates as canonical storage.
    Identity,
    /// Canonical storage has shape `[canonical_rows, canonical_cols]`; the logical alias view has
    /// transposed shape `[canonical_cols, canonical_rows]` (`view[c, r] == canonical[r, c]`).
    Transpose2D {
        canonical_rows: usize,
        canonical_cols: usize,
    },
}

impl AliasLayoutTransform {
    pub fn validate_for_numel(self, expected_numel: usize) -> CoreResult<()> {
        match self {
            Self::Identity => Ok(()),
            Self::Transpose2D {
                canonical_rows,
                canonical_cols,
            } => {
                if canonical_rows == 0
                    || canonical_cols == 0
                    || canonical_rows.checked_mul(canonical_cols) != Some(expected_numel)
                {
                    return Err(CoreError::InvalidLayout(
                        "Transpose2D canonical_rows * canonical_cols mismatch with canonical numel",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Maps a logical view gradient slice back into canonical `[canonical_rows, canonical_cols]`
    /// physical coordinates (`§6.2` item 4, `V03`).
    pub fn map_grad_to_canonical(self, logical_grad: &[f32]) -> CoreResult<Vec<f32>> {
        self.project_grad_preserve_non_finite(logical_grad, logical_grad.len())
    }

    /// Maps a logical view gradient to canonical coordinates while preserving any `NaN`/`Inf`
    /// elements so multi-rank steps always enter collective finiteness voting in lockstep (`V05`).
    pub fn project_grad_preserve_non_finite(
        self,
        logical_grad: &[f32],
        expected_numel: usize,
    ) -> CoreResult<Vec<f32>> {
        if logical_grad.len() != expected_numel {
            return Err(CoreError::InvalidLayout(
                "logical visit gradient length mismatch with canonical numel",
            ));
        }
        self.validate_for_numel(expected_numel)?;
        match self {
            Self::Identity => Ok(logical_grad.to_vec()),
            Self::Transpose2D {
                canonical_rows,
                canonical_cols,
            } => {
                let mut canonical = vec![0.0_f32; expected_numel];
                for c in 0..canonical_cols {
                    for r in 0..canonical_rows {
                        canonical[r * canonical_cols + c] = logical_grad[c * canonical_rows + r];
                    }
                }
                Ok(canonical)
            }
        }
    }

    /// Projects canonical `[canonical_rows, canonical_cols]` weights into the logical view layout.
    pub fn project_canonical_to_view(self, canonical_weights: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate_for_numel(canonical_weights.len())?;
        match self {
            Self::Identity => Ok(canonical_weights.to_vec()),
            Self::Transpose2D {
                canonical_rows,
                canonical_cols,
            } => {
                let mut view = vec![0.0_f32; canonical_weights.len()];
                for r in 0..canonical_rows {
                    for c in 0..canonical_cols {
                        view[c * canonical_rows + r] = canonical_weights[r * canonical_cols + c];
                    }
                }
                Ok(view)
            }
        }
    }
}

/// Checked `u64` source file range binding for a canonical physical tensor (`§7.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamSourceSlice {
    pub shard_rel_path: String,
    pub tensor_name: String,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub wire_dtype: DType,
    pub shape: Vec<u64>,
}

impl ParamSourceSlice {
    pub fn validate_checked(&self, expected_numel: usize) -> CoreResult<()> {
        if self.shard_rel_path.trim().is_empty() || self.tensor_name.trim().is_empty() {
            return Err(CoreError::Config(
                "ParamSourceSlice shard_rel_path and tensor_name must be non-empty",
            ));
        }
        let computed_bytes = validate_tensor_shape_and_offset(
            &TensorStoragePrecheckSpec {
                name: self.tensor_name.clone(),
                dtype: self.wire_dtype,
                shape: self.shape.clone(),
                allow_empty: false,
                rel_offset: self.byte_offset,
            },
            u64::MAX / (self.wire_dtype.element_bytes().max(1) as u64),
            None,
        )?;
        if computed_bytes != self.byte_len {
            return Err(CoreError::InvalidLayout(
                "ParamSourceSlice byte_len does not match shape * wire_dtype",
            ));
        }
        let numel_u64 = u64::try_from(expected_numel)
            .map_err(|_| CoreError::InvalidLayout("expected_numel u64 overflow"))?;
        let shape_numel = self
            .shape
            .iter()
            .copied()
            .try_fold(1_u64, u64::checked_mul)
            .ok_or(CoreError::ResourceExhausted(
                "ParamSourceSlice shape numel overflow",
            ))?;
        if shape_numel != numel_u64 {
            return Err(CoreError::InvalidLayout(
                "ParamSourceSlice shape numel does not match ParamAliasTable len",
            ));
        }
        Ok(())
    }
}

/// Raw logical parameter registration input consumed by [`ParamCatalog::build_from_alias_table`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalParamRegistration {
    pub logical_param_id: ParamId,
    pub logical_name: String,
    /// Optional explicit canonical target expected by the graph compiler; used to detect orphan
    /// aliases or mismatched canonical targets (`V03`).
    pub declared_canonical_id: Option<ParamId>,
    pub declared_alias_group: Option<String>,
    pub transform: AliasLayoutTransform,
    pub trainable: bool,
    pub weight_decay: bool,
    pub explicitly_cloned_from: Option<ParamId>,
    /// Present on canonical storage entries (and optional on secondary views if identical).
    pub source: Option<ParamSourceSlice>,
    pub preferred_owner_rank: Option<usize>,
    pub frozen_sha256: Option<String>,
}

/// Resolved logical alias view attached to a canonical [`ParamCatalogEntry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalAliasDescriptor {
    pub logical_param_id: ParamId,
    pub logical_name: String,
    pub canonical_param_id: ParamId,
    pub alias_group: Option<String>,
    pub transform: AliasLayoutTransform,
    pub trainable: bool,
    pub explicitly_cloned_from: Option<ParamId>,
}

/// Canonical physical parameter catalog entry constructed AFTER alias normalization (`§7.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamCatalogEntry {
    pub canonical_param_id: ParamId,
    pub canonical_name: String,
    pub source: ParamSourceSlice,
    pub numel: usize,
    pub trainable: bool,
    pub weight_decay: bool,
    pub alias_group: Option<String>,
    pub member_aliases: Vec<LogicalAliasDescriptor>,
    pub owner_rank: usize,
    pub owner_shard_elem_range: (usize, usize),
    pub param_version: u64,
    pub frozen_sha256: Option<String>,
}

/// Canonical parameter catalog (`D11`, `§7.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamCatalog {
    world_size: usize,
    canonical_entries: BTreeMap<ParamId, ParamCatalogEntry>,
    logical_to_canonical: BTreeMap<ParamId, LogicalAliasDescriptor>,
    name_to_logical: BTreeMap<String, ParamId>,
}

/// Computes lowercase SHA-256 hex of an IEEE-754 little-endian `f32` slice for frozen verification.
#[must_use]
pub fn compute_f32_slice_sha256(weights: &[f32]) -> String {
    let mut raw = Vec::with_capacity(weights.len() * 4);
    for &v in weights {
        raw.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&raw)
}

fn catalog_alias_err(
    param_label: impl Into<String>,
    expected: impl Into<String>,
    actual: impl Into<String>,
) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::WeightAlias,
        "",
        None,
        Some(param_label.into()),
        expected,
        actual,
        "canonicalize aliases via ParamAliasTable, unshare conflicting frozen/trainable views via clone_parameter, and eliminate orphan aliases",
    ))
}

impl ParamCatalog {
    /// Builds a verified [`ParamCatalog`] strictly AFTER [`ParamAliasTable`] canonicalization (`§7.2`, `V03`).
    pub fn build_from_alias_table(
        alias_table: &ParamAliasTable,
        registrations: &[LogicalParamRegistration],
        world_size: usize,
        initial_version: u64,
    ) -> CoreResult<Self> {
        if world_size == 0 {
            return Err(CoreError::Config("ParamCatalog world_size must be >= 1"));
        }
        if registrations.is_empty() {
            return Err(CoreError::Config(
                "ParamCatalog requires at least one parameter registration",
            ));
        }

        let mut reg_by_id: BTreeMap<ParamId, &LogicalParamRegistration> = BTreeMap::new();
        let mut name_to_logical: BTreeMap<String, ParamId> = BTreeMap::new();

        for reg in registrations {
            if reg.logical_name.trim().is_empty() {
                return Err(CoreError::Config("logical parameter name cannot be empty"));
            }
            if reg_by_id.insert(reg.logical_param_id, reg).is_some() {
                return Err(catalog_alias_err(
                    format!("param_{}", reg.logical_param_id.0),
                    "unique logical ParamId",
                    "duplicate logical ParamId in registrations",
                ));
            }
            if name_to_logical
                .insert(reg.logical_name.clone(), reg.logical_param_id)
                .is_some()
            {
                return Err(catalog_alias_err(
                    reg.logical_name.clone(),
                    "unique logical parameter name",
                    "duplicate logical parameter name in registrations",
                ));
            }
            // Reject orphan alias whose declared canonical ParamId does not exist in registrations or table (`V03`)!
            let binding = alias_table.entry(reg.logical_param_id).ok_or_else(|| {
                catalog_alias_err(
                    reg.logical_name.clone(),
                    "registered in ParamAliasTable",
                    "orphan registration missing from ParamAliasTable",
                )
            })?;
            if let Some(decl_canon) = reg.declared_canonical_id {
                if !alias_table.entries().contains_key(&decl_canon) {
                    return Err(catalog_alias_err(
                        reg.logical_name.clone(),
                        format!("existing canonical param_{}", decl_canon.0),
                        "orphan alias pointing to non-existent canonical ParamId",
                    ));
                }
                if decl_canon != binding.canonical_storage_id {
                    return Err(catalog_alias_err(
                        reg.logical_name.clone(),
                        format!("canonical param_{}", binding.canonical_storage_id.0),
                        format!("mismatched declared canonical param_{}", decl_canon.0),
                    ));
                }
            }
            let table_group = match &binding.ownership {
                ParamOwnership::SharedAlias { alias_group } => Some(alias_group.as_str()),
                ParamOwnership::Owned | ParamOwnership::Frozen => None,
            };
            if reg.declared_alias_group.as_deref() != table_group {
                return Err(catalog_alias_err(
                    reg.logical_name.clone(),
                    format!("alias_group {:?}", table_group),
                    format!("declared_alias_group {:?}", reg.declared_alias_group),
                ));
            }
            let table_trainable = !matches!(binding.ownership, ParamOwnership::Frozen);
            if reg.trainable != table_trainable {
                return Err(catalog_alias_err(
                    reg.logical_name.clone(),
                    format!("trainable={table_trainable} in ParamAliasTable"),
                    format!(
                        "trainable={} in registration (freeze conflict)",
                        reg.trainable
                    ),
                ));
            }
            if let Some(src_clone) = reg.explicitly_cloned_from {
                if src_clone == reg.logical_param_id
                    || !alias_table.entries().contains_key(&src_clone)
                    || !matches!(binding.ownership, ParamOwnership::Owned)
                {
                    return Err(catalog_alias_err(
                        reg.logical_name.clone(),
                        "independent Owned clone from registered source ParamId",
                        "invalid clone provenance or still aliased",
                    ));
                }
            }
        }

        // Every ParamAliasTable entry MUST be accounted for in registrations (no dangling table entries!).
        for &pid in alias_table.entries().keys() {
            if !reg_by_id.contains_key(&pid) {
                return Err(catalog_alias_err(
                    format!("param_{}", pid.0),
                    "present in ParamCatalog registrations",
                    "missing registration for ParamAliasTable binding",
                ));
            }
        }

        // Group logical descriptors under their canonical ParamId AFTER alias normalization!
        let mut grouped_members: BTreeMap<ParamId, Vec<&LogicalParamRegistration>> =
            BTreeMap::new();
        for (&pid, reg) in &reg_by_id {
            let canon_id = alias_table.canonical_id(pid).ok_or_else(|| {
                catalog_alias_err(
                    reg.logical_name.clone(),
                    "canonical_id resolved",
                    "unresolved canonical_id",
                )
            })?;
            grouped_members.entry(canon_id).or_default().push(*reg);
        }

        let mut canonical_entries = BTreeMap::new();
        let mut logical_to_canonical = BTreeMap::new();

        for (canon_ordinal, (canon_id, members)) in grouped_members.into_iter().enumerate() {
            let canon_binding = alias_table.entry(canon_id).ok_or_else(|| {
                catalog_alias_err(
                    format!("param_{}", canon_id.0),
                    "canonical entry present in ParamAliasTable",
                    "orphan alias group missing canonical storage entry",
                )
            })?;
            let canon_reg = reg_by_id.get(&canon_id).copied().ok_or_else(|| {
                catalog_alias_err(
                    format!("param_{}", canon_id.0),
                    "canonical registration present",
                    "orphan alias group missing canonical registration",
                )
            })?;
            if canon_reg.transform != AliasLayoutTransform::Identity {
                return Err(catalog_alias_err(
                    canon_reg.logical_name.clone(),
                    "Identity transform on canonical physical storage parameter",
                    format!("{:?}", canon_reg.transform),
                ));
            }

            let numel = canon_binding.len;
            let trainable = canon_reg.trainable;
            let alias_group = canon_reg.declared_alias_group.clone();

            // Enforce zero freeze conflicts across all members of this canonical group (`V03`)!
            let mut resolved_members = Vec::with_capacity(members.len());
            for m in &members {
                if m.trainable != trainable {
                    return Err(catalog_alias_err(
                        m.logical_name.clone(),
                        format!("uniform trainable={trainable} across alias group"),
                        format!(
                            "conflicting trainable={} without clone_parameter",
                            m.trainable
                        ),
                    ));
                }
                if m.weight_decay != canon_reg.weight_decay {
                    return Err(catalog_alias_err(
                        m.logical_name.clone(),
                        format!("uniform weight_decay={}", canon_reg.weight_decay),
                        format!("conflicting weight_decay={}", m.weight_decay),
                    ));
                }
                m.transform.validate_for_numel(numel)?;
                if let Some(ref m_src) = m.source
                    && let Some(ref c_src) = canon_reg.source
                    && m_src != c_src
                {
                    return Err(catalog_alias_err(
                        m.logical_name.clone(),
                        "matching canonical ParamSourceSlice",
                        "conflicting source slice inside alias group",
                    ));
                }

                let desc = LogicalAliasDescriptor {
                    logical_param_id: m.logical_param_id,
                    logical_name: m.logical_name.clone(),
                    canonical_param_id: canon_id,
                    alias_group: m.declared_alias_group.clone(),
                    transform: m.transform,
                    trainable: m.trainable,
                    explicitly_cloned_from: m.explicitly_cloned_from,
                };
                logical_to_canonical.insert(m.logical_param_id, desc.clone());
                resolved_members.push(desc);
            }

            // Orphan single-member SharedAlias check if declared as secondary without canonical root:
            // (already checked canon_id exists; also reject `SharedAlias` with < 1 member or invalid sha256).
            let source = canon_reg.source.clone().ok_or_else(|| {
                catalog_alias_err(
                    canon_reg.logical_name.clone(),
                    "ParamSourceSlice on canonical parameter",
                    "missing source slice",
                )
            })?;
            source.validate_checked(numel)?;

            let frozen_sha256 = if trainable {
                if canon_reg.frozen_sha256.is_some() {
                    return Err(CoreError::Config(
                        "trainable canonical parameter must not carry frozen_sha256",
                    ));
                }
                None
            } else {
                let fp = canon_reg.frozen_sha256.clone().ok_or_else(|| {
                    CoreError::Compose(Box::new(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        "",
                        None,
                        Some(canon_reg.logical_name.clone()),
                        "64-char lowercase SHA-256 fingerprint on frozen parameter",
                        "missing frozen_sha256",
                        "capture frozen SHA-256 before building ParamCatalog",
                    )))
                })?;
                if !is_valid_lower_sha256(&fp) {
                    return Err(CoreError::Config(
                        "frozen_sha256 must be a 64-char lowercase hex SHA-256",
                    ));
                }
                Some(fp)
            };

            let owner_rank = match canon_reg.preferred_owner_rank {
                Some(r) if r < world_size => r,
                Some(_) => {
                    return Err(CoreError::Config(
                        "preferred_owner_rank exceeds ParamCatalog world_size",
                    ));
                }
                None => canon_ordinal % world_size,
            };
            let chunk = numel.div_ceil(world_size);
            let start = (owner_rank * chunk).min(numel);
            let end = (start + chunk).min(numel);

            canonical_entries.insert(
                canon_id,
                ParamCatalogEntry {
                    canonical_param_id: canon_id,
                    canonical_name: canon_reg.logical_name.clone(),
                    source,
                    numel,
                    trainable,
                    weight_decay: canon_reg.weight_decay,
                    alias_group,
                    member_aliases: resolved_members,
                    owner_rank,
                    owner_shard_elem_range: (start, end),
                    param_version: initial_version,
                    frozen_sha256,
                },
            );
        }

        // Verify zero duplicate source slice ranges among distinct trainable canonical parameters!
        let mut seen_trainable_slices: BTreeSet<(&str, &str, u64, u64)> = BTreeSet::new();
        for entry in canonical_entries.values() {
            if entry.trainable
                && entry
                    .member_aliases
                    .iter()
                    .all(|a| a.explicitly_cloned_from.is_none())
            {
                let key = (
                    entry.source.shard_rel_path.as_str(),
                    entry.source.tensor_name.as_str(),
                    entry.source.byte_offset,
                    entry.source.byte_len,
                );
                if !seen_trainable_slices.insert(key) {
                    return Err(catalog_alias_err(
                        entry.canonical_name.clone(),
                        "aliased source tensor unified into one canonical ParamId",
                        "two distinct trainable canonical parameters bind identical source range without clone_parameter",
                    ));
                }
            }
        }

        Ok(Self {
            world_size,
            canonical_entries,
            logical_to_canonical,
            name_to_logical,
        })
    }

    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    #[must_use]
    pub fn canonical_entries(&self) -> &BTreeMap<ParamId, ParamCatalogEntry> {
        &self.canonical_entries
    }

    #[must_use]
    pub fn canonical_entry(&self, canonical_id: ParamId) -> Option<&ParamCatalogEntry> {
        self.canonical_entries.get(&canonical_id)
    }

    #[must_use]
    pub fn resolve_logical(&self, logical_id: ParamId) -> Option<&LogicalAliasDescriptor> {
        self.logical_to_canonical.get(&logical_id)
    }

    #[must_use]
    pub fn resolve_name(&self, logical_name: &str) -> Option<&LogicalAliasDescriptor> {
        self.name_to_logical
            .get(logical_name)
            .and_then(|id| self.logical_to_canonical.get(id))
    }

    #[must_use]
    pub fn canonical_trainable_ids(&self) -> Vec<ParamId> {
        self.canonical_entries
            .values()
            .filter(|e| e.trainable)
            .map(|e| e.canonical_param_id)
            .collect()
    }

    #[must_use]
    pub fn canonical_frozen_ids(&self) -> Vec<ParamId> {
        self.canonical_entries
            .values()
            .filter(|e| !e.trainable)
            .map(|e| e.canonical_param_id)
            .collect()
    }

    /// Maps a logical parameter gradient visit (including `Transpose2D` tied-head views) back into
    /// its canonical `(ParamId, canonical_grad)` physical coordinates (`V03`).
    pub fn map_visit_grad_to_canonical(
        &self,
        logical_id: ParamId,
        logical_grad: &[f32],
    ) -> CoreResult<(ParamId, Vec<f32>)> {
        let desc = self.logical_to_canonical.get(&logical_id).ok_or_else(|| {
            catalog_alias_err(
                format!("param_{}", logical_id.0),
                "registered logical ParamId",
                "unknown logical ParamId",
            )
        })?;
        let canon = self
            .canonical_entries
            .get(&desc.canonical_param_id)
            .ok_or_else(|| {
                catalog_alias_err(
                    desc.logical_name.clone(),
                    "canonical entry present",
                    "missing canonical entry",
                )
            })?;
        if logical_grad.len() != canon.numel {
            return Err(CoreError::InvalidLayout(
                "visit gradient length does not match canonical parameter numel",
            ));
        }
        if logical_grad.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite visit gradient rejected in map_visit_grad_to_canonical",
            ));
        }
        let mapped = desc.transform.map_grad_to_canonical(logical_grad)?;
        Ok((desc.canonical_param_id, mapped))
    }

    /// Verifies that a frozen canonical parameter's FP32 values match its sealed `frozen_sha256`.
    pub fn verify_frozen_weights(&self, canonical_id: ParamId, weights: &[f32]) -> CoreResult<()> {
        let entry = self.canonical_entries.get(&canonical_id).ok_or_else(|| {
            catalog_alias_err(
                format!("param_{}", canonical_id.0),
                "registered canonical ParamId",
                "unknown canonical ParamId",
            )
        })?;
        let expected = entry.frozen_sha256.as_deref().ok_or(CoreError::Config(
            "verify_frozen_weights called on trainable parameter",
        ))?;
        if weights.len() != entry.numel {
            return Err(CoreError::InvalidLayout(
                "frozen weights length mismatch with ParamCatalogEntry",
            ));
        }
        let actual = compute_f32_slice_sha256(weights);
        if actual != expected {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                "",
                None,
                Some(entry.canonical_name.clone()),
                expected,
                actual,
                "frozen parameter weights drifted from sealed SHA-256",
            )));
        }
        Ok(())
    }

    /// Clones this catalog with all trainable canonical entries rebound to `target_version`.
    #[must_use]
    pub fn clone_at_trainable_version(&self, target_version: u64) -> Self {
        let mut copy = self.clone();
        for entry in copy.canonical_entries.values_mut() {
            if entry.trainable {
                entry.param_version = target_version;
            }
        }
        copy
    }

    pub fn advance_param_version(&mut self, expected_v: u64, next_v: u64) -> CoreResult<()> {
        if next_v != expected_v.saturating_add(1) {
            return Err(CoreError::InvalidLayout(
                "ParamCatalog version advance must be monotonic v -> v + 1",
            ));
        }
        for entry in self.canonical_entries.values_mut() {
            if entry.trainable {
                if entry.param_version != expected_v {
                    return Err(CoreError::InvalidLayout(
                        "ParamCatalog entry version out of sync before advance",
                    ));
                }
                entry.param_version = next_v;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_src(name: &str, offset: u64, shape: Vec<u64>) -> ParamSourceSlice {
        let numel: u64 = shape.iter().product();
        ParamSourceSlice {
            shard_rel_path: "model-00001.safetensors".into(),
            tensor_name: name.into(),
            byte_offset: offset,
            byte_len: numel * 4,
            wire_dtype: DType::FP32,
            shape,
        }
    }

    #[test]
    fn v03_transposed_tied_head_clone_freeze_conflict_and_orphan_alias_validation() {
        let mut table = ParamAliasTable::new();
        let p_emb = ParamId(1);
        let p_tied_lm = ParamId(2);
        let p_frozen = ParamId(3);
        let p_cloned = ParamId(4);

        table.register_shared(p_emb, "tied_vocab", 6).unwrap(); // [2, 3]
        table.register_shared(p_tied_lm, "tied_vocab", 6).unwrap(); // transposed [3, 2]
        let frozen_vals = vec![0.5_f32, -1.0, 2.0, 0.25];
        table.register_frozen(p_frozen, &frozen_vals, None).unwrap();

        let mut storage = BTreeMap::from([(p_emb, vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])]);
        table
            .clone_parameter(p_emb, p_cloned, &mut storage)
            .unwrap();

        let regs = vec![
            LogicalParamRegistration {
                logical_param_id: p_emb,
                logical_name: "tok_embeddings.weight".into(),
                declared_canonical_id: Some(p_emb),
                declared_alias_group: Some("tied_vocab".into()),
                transform: AliasLayoutTransform::Identity,
                trainable: true,
                weight_decay: true,
                explicitly_cloned_from: None,
                source: Some(mk_src("tok_embeddings.weight", 0, vec![2, 3])),
                preferred_owner_rank: Some(0),
                frozen_sha256: None,
            },
            LogicalParamRegistration {
                logical_param_id: p_tied_lm,
                logical_name: "lm_head.weight_tied_t".into(),
                declared_canonical_id: Some(p_emb),
                declared_alias_group: Some("tied_vocab".into()),
                transform: AliasLayoutTransform::Transpose2D {
                    canonical_rows: 2,
                    canonical_cols: 3,
                },
                trainable: true,
                weight_decay: true,
                explicitly_cloned_from: None,
                source: None,
                preferred_owner_rank: None,
                frozen_sha256: None,
            },
            LogicalParamRegistration {
                logical_param_id: p_frozen,
                logical_name: "trunk.norm.weight".into(),
                declared_canonical_id: Some(p_frozen),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: false,
                weight_decay: false,
                explicitly_cloned_from: None,
                source: Some(mk_src("trunk.norm.weight", 24, vec![4])),
                preferred_owner_rank: Some(1),
                frozen_sha256: Some(compute_f32_slice_sha256(&frozen_vals)),
            },
            LogicalParamRegistration {
                logical_param_id: p_cloned,
                logical_name: "aux_head.cloned_weight".into(),
                declared_canonical_id: Some(p_cloned),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: true,
                weight_decay: true,
                explicitly_cloned_from: Some(p_emb),
                source: Some(mk_src("tok_embeddings.weight", 0, vec![2, 3])),
                preferred_owner_rank: Some(1),
                frozen_sha256: None,
            },
        ];

        let catalog = ParamCatalog::build_from_alias_table(&table, &regs, 2, 1).unwrap();
        // Canonical deduplication: p_emb and p_tied_lm share ONE canonical entry (3 total, NOT 4!)
        assert_eq!(catalog.canonical_entries().len(), 3);
        assert_eq!(catalog.canonical_trainable_ids(), vec![p_emb, p_cloned]);
        catalog
            .verify_frozen_weights(p_frozen, &frozen_vals)
            .unwrap();
        // 1-bit mutation in frozen weight MUST fail SHA-256 verification!
        let mut mutated_frozen = frozen_vals;
        mutated_frozen[2] += 1e-6;
        assert!(
            catalog
                .verify_frozen_weights(p_frozen, &mutated_frozen)
                .is_err()
        );

        // Transposed 2D gradient mapping: view is [3, 2] -> canonical [2, 3]
        // view = [[10, 20], [30, 40], [50, 60]] -> canonical = [[10, 30, 50], [20, 40, 60]]
        let (cid, mapped) = catalog
            .map_visit_grad_to_canonical(p_tied_lm, &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
            .unwrap();
        assert_eq!(cid, p_emb);
        assert_eq!(mapped, vec![10.0, 30.0, 50.0, 20.0, 40.0, 60.0]);

        // Negative control 1 (V03): Freeze conflict inside alias group MUST fail!
        let mut bad_freeze = regs.clone();
        bad_freeze[1].trainable = false;
        assert!(ParamCatalog::build_from_alias_table(&table, &bad_freeze, 2, 1).is_err());

        // Negative control 2 (V03): Orphan alias pointing to non-existent canonical ParamId(999) MUST fail!
        let mut bad_orphan = regs;
        bad_orphan[1].declared_canonical_id = Some(ParamId(999));
        assert!(ParamCatalog::build_from_alias_table(&table, &bad_orphan, 2, 1).is_err());
    }
}
