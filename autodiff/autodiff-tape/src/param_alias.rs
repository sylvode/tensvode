//! Parameter ownership, alias-group gradient reduction, independent cloning,
//! and frozen-parameter drift guards for `A3.03`.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_model_ir::sha256_hex;

/// Ownership & mutability contract for a logical parameter slot in a composed graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamOwnership {
    /// Independently owned trainable parameter with dedicated optimizer state.
    Owned,
    /// Shared parameter bound to a named `alias_group`; all visits/passes/subnets
    /// accumulate into one canonical storage slot and apply optimizer updates once.
    SharedAlias { alias_group: String },
    /// Immutable parameter: weights and optimizer moments MUST remain byte-identical,
    /// while backward passes still propagate input gradients (`dX`) to upstream nodes.
    Frozen,
}

/// Metadata entry tracked for each registered logical parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamBindingEntry {
    pub param_id: ParamId,
    pub canonical_storage_id: ParamId,
    pub ownership: ParamOwnership,
    pub len: usize,
}

/// Frozen snapshot fingerprint used to enforce byte-exact immutability of frozen tensors
/// and their optimizer moments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenParamFingerprint {
    pub param_id: ParamId,
    pub weight_sha256: String,
    pub moment_sha256: Option<String>,
}

/// Aggregated gradient ready for a single optimizer update on a canonical trainable parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalGradUpdate {
    pub canonical_param_id: ParamId,
    pub alias_group: Option<String>,
    pub visit_count: usize,
    pub grad: Vec<f32>,
}

/// Registry enforcing parameter ownership, alias-group consistency, independent cloning,
/// and frozen-parameter drift verification.
#[derive(Clone, Debug, Default)]
pub struct ParamAliasTable {
    entries: BTreeMap<ParamId, ParamBindingEntry>,
    alias_canonical: BTreeMap<String, (ParamId, usize)>,
    frozen_fingerprints: BTreeMap<ParamId, FrozenParamFingerprint>,
}

impl ParamAliasTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an independently owned trainable parameter.
    pub fn register_owned(&mut self, param_id: ParamId, len: usize) -> CoreResult<()> {
        self.register(param_id, ParamOwnership::Owned, len)
    }

    /// Registers a parameter bound to a shared `alias_group`.
    pub fn register_shared(
        &mut self,
        param_id: ParamId,
        alias_group: impl Into<String>,
        len: usize,
    ) -> CoreResult<()> {
        self.register(
            param_id,
            ParamOwnership::SharedAlias {
                alias_group: alias_group.into(),
            },
            len,
        )
    }

    /// Registers a frozen parameter and captures its exact initial weight (and optional moment) digest.
    pub fn register_frozen(
        &mut self,
        param_id: ParamId,
        weights: &[f32],
        moments: Option<(&[f32], &[f32])>,
    ) -> CoreResult<()> {
        if weights.is_empty() || weights.iter().any(|v| !v.is_finite()) {
            return Err(alias_err(
                param_id,
                "finite non-empty frozen weights",
                "empty or non-finite weights",
            ));
        }
        self.register(param_id, ParamOwnership::Frozen, weights.len())?;
        let moment_sha256 = match moments {
            Some((m, v)) => {
                if m.len() != weights.len() || v.len() != weights.len() {
                    return Err(alias_err(
                        param_id,
                        format!("moment len {}", weights.len()),
                        format!("m={} v={}", m.len(), v.len()),
                    ));
                }
                Some(digest_f32_pair(m, v))
            }
            None => None,
        };
        self.frozen_fingerprints.insert(
            param_id,
            FrozenParamFingerprint {
                param_id,
                weight_sha256: digest_f32_slice(weights),
                moment_sha256,
            },
        );
        Ok(())
    }

    /// Registers a logical parameter binding, rejecting invalid or conflicting alias bindings.
    pub fn register(
        &mut self,
        param_id: ParamId,
        ownership: ParamOwnership,
        len: usize,
    ) -> CoreResult<()> {
        if len == 0 {
            return Err(alias_err(param_id, "len >= 1", "len == 0"));
        }
        if let Some(existing) = self.entries.get(&param_id) {
            if existing.ownership != ownership || existing.len != len {
                return Err(alias_err(
                    param_id,
                    format!("{:?} len={}", existing.ownership, existing.len),
                    format!("{ownership:?} len={len}"),
                ));
            }
            return Ok(());
        }

        let canonical_storage_id = match &ownership {
            ParamOwnership::Owned | ParamOwnership::Frozen => {
                // Reject if another alias group already claimed this param_id as canonical storage
                // under a conflicting ownership mode.
                if let Some((grp, _)) = self
                    .alias_canonical
                    .iter()
                    .find(|(_, (canon, _))| *canon == param_id)
                {
                    return Err(alias_err(
                        param_id,
                        format!("SharedAlias({grp})"),
                        format!("{ownership:?}"),
                    ));
                }
                param_id
            }
            ParamOwnership::SharedAlias { alias_group } => {
                if alias_group.trim().is_empty() {
                    return Err(alias_err(
                        param_id,
                        "non-empty alias_group",
                        "empty alias_group",
                    ));
                }
                if let Some(&(canon_id, expected_len)) = self.alias_canonical.get(alias_group) {
                    if expected_len != len {
                        return Err(alias_err(
                            param_id,
                            format!("alias_group `{alias_group}` len={expected_len}"),
                            format!("len={len}"),
                        ));
                    }
                    if matches!(
                        self.entries.get(&canon_id).map(|e| &e.ownership),
                        Some(ParamOwnership::Frozen)
                    ) {
                        return Err(alias_err(
                            param_id,
                            "trainable alias group",
                            "frozen canonical storage",
                        ));
                    }
                    canon_id
                } else {
                    self.alias_canonical
                        .insert(alias_group.clone(), (param_id, len));
                    param_id
                }
            }
        };

        self.entries.insert(
            param_id,
            ParamBindingEntry {
                param_id,
                canonical_storage_id,
                ownership,
                len,
            },
        );
        Ok(())
    }

    /// Clones an existing parameter into an independent `Owned` storage slot (`new_param`),
    /// copying weight values into `storage` so future updates to either copy never alias.
    pub fn clone_parameter(
        &mut self,
        source_param: ParamId,
        new_param: ParamId,
        storage: &mut BTreeMap<ParamId, Vec<f32>>,
    ) -> CoreResult<()> {
        if source_param == new_param {
            return Err(alias_err(
                new_param,
                "distinct ParamId for clone",
                "source_param == new_param",
            ));
        }
        if self.entries.contains_key(&new_param) {
            return Err(alias_err(
                new_param,
                "unregistered clone ParamId",
                "already registered",
            ));
        }
        let src_entry =
            self.entries.get(&source_param).cloned().ok_or_else(|| {
                alias_err(source_param, "registered source ParamId", "unregistered")
            })?;
        let src_weights = storage
            .get(&src_entry.canonical_storage_id)
            .ok_or_else(|| {
                alias_err(
                    src_entry.canonical_storage_id,
                    "source weights present in storage",
                    "missing weights",
                )
            })?
            .clone();
        if src_weights.len() != src_entry.len {
            return Err(alias_err(
                source_param,
                format!("weights len {}", src_entry.len),
                format!("weights len {}", src_weights.len()),
            ));
        }
        self.register_owned(new_param, src_entry.len)?;
        storage.insert(new_param, src_weights);
        Ok(())
    }

    #[must_use]
    pub fn entry(&self, param_id: ParamId) -> Option<&ParamBindingEntry> {
        self.entries.get(&param_id)
    }

    #[must_use]
    pub fn canonical_id(&self, param_id: ParamId) -> Option<ParamId> {
        self.entries.get(&param_id).map(|e| e.canonical_storage_id)
    }

    #[must_use]
    pub fn is_frozen(&self, param_id: ParamId) -> bool {
        matches!(
            self.entries.get(&param_id).map(|e| &e.ownership),
            Some(ParamOwnership::Frozen)
        )
    }

    #[must_use]
    pub fn entries(&self) -> &BTreeMap<ParamId, ParamBindingEntry> {
        &self.entries
    }

    /// Returns the sorted set of unique canonical trainable `ParamId`s (each alias group appears once).
    #[must_use]
    pub fn canonical_trainable_ids(&self) -> Vec<ParamId> {
        let mut set = BTreeSet::new();
        for entry in self.entries.values() {
            if !matches!(entry.ownership, ParamOwnership::Frozen) {
                set.insert(entry.canonical_storage_id);
            }
        }
        set.into_iter().collect()
    }

    /// Verifies that every `Frozen` parameter's weights AND optimizer moments remain byte-identical
    /// to their frozen snapshot. Rejects any drift immediately.
    pub fn verify_no_frozen_drift(
        &self,
        weights: &BTreeMap<ParamId, Vec<f32>>,
        moments: &BTreeMap<ParamId, (Vec<f32>, Vec<f32>)>,
    ) -> CoreResult<()> {
        for (&pid, fp) in &self.frozen_fingerprints {
            let cur_w = weights.get(&pid).ok_or_else(|| {
                alias_err(pid, "frozen weights present", "frozen weights missing")
            })?;
            let actual_w = digest_f32_slice(cur_w);
            if actual_w != fp.weight_sha256 {
                return Err(alias_err(
                    pid,
                    format!("frozen weight sha256 {}", fp.weight_sha256),
                    format!("drifted weight sha256 {actual_w}"),
                ));
            }
            match (&fp.moment_sha256, moments.get(&pid)) {
                (Some(expected_m), Some((m, v))) => {
                    let actual_m = digest_f32_pair(m, v);
                    if actual_m != *expected_m {
                        return Err(alias_err(
                            pid,
                            format!("frozen moment sha256 {expected_m}"),
                            format!("drifted moment sha256 {actual_m}"),
                        ));
                    }
                }
                (Some(expected_m), None) => {
                    return Err(alias_err(
                        pid,
                        format!("frozen moment sha256 {expected_m}"),
                        "frozen moment state dropped",
                    ));
                }
                (None, Some(_)) => {
                    return Err(alias_err(
                        pid,
                        "no optimizer moments for frozen param",
                        "unexpected optimizer moments created for frozen param",
                    ));
                }
                (None, None) => {}
            }
        }
        Ok(())
    }

    /// Validates that a checkpoint's parameter table matches all canonical storage slots and lengths.
    pub fn verify_checkpoint_bindings(
        &self,
        ckpt_params: &BTreeMap<String, Vec<f32>>,
        param_names: &BTreeMap<ParamId, String>,
    ) -> CoreResult<()> {
        let mut expected_canonical: BTreeSet<ParamId> = BTreeSet::new();
        for entry in self.entries.values() {
            expected_canonical.insert(entry.canonical_storage_id);
        }
        for cid in expected_canonical {
            let name = param_names.get(&cid).ok_or_else(|| {
                alias_err(cid, "checkpoint parameter name mapping", "missing name")
            })?;
            let vals = ckpt_params.get(name).ok_or_else(|| {
                CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightDigest,
                    "",
                    None,
                    Some(name.clone()),
                    "checkpoint tensor present for canonical ParamId",
                    "missing tensor in checkpoint",
                    "ensure checkpoint bindings include every canonical parameter slot",
                ))
            })?;
            let expected_len = self
                .entries
                .get(&cid)
                .map(|e| e.len)
                .ok_or_else(|| alias_err(cid, "canonical entry", "missing entry"))?;
            if vals.len() != expected_len {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightDigest,
                    "",
                    None,
                    Some(name.clone()),
                    format!("len={expected_len}"),
                    format!("len={}", vals.len()),
                    "checkpoint tensor length must exactly match ParamAliasTable binding",
                )));
            }
        }
        Ok(())
    }
}

/// Per-step gradient collector backed by [`ParamAliasTable`].
/// Accumulates gradients across multiple visits/passes/subnets into canonical storage slots
/// and discards weight gradients for `Frozen` parameters while keeping upstream `dX` independent.
#[derive(Clone, Debug)]
pub struct AliasAwareGradCollector {
    grads: BTreeMap<ParamId, Vec<f32>>,
    visits: BTreeMap<ParamId, usize>,
    alias_labels: BTreeMap<ParamId, Option<String>>,
}

impl AliasAwareGradCollector {
    #[must_use]
    pub fn new() -> Self {
        Self {
            grads: BTreeMap::new(),
            visits: BTreeMap::new(),
            alias_labels: BTreeMap::new(),
        }
    }

    /// Accumulates a gradient visit for `param_id`.
    /// - `SharedAlias` visits resolve to the canonical storage slot and sum elementwise.
    /// - `Owned` visits sum into their own slot.
    /// - `Frozen` visits validate length & finiteness and discard parameter weight gradients.
    pub fn accumulate_visit(
        &mut self,
        table: &ParamAliasTable,
        param_id: ParamId,
        grad: &[f32],
    ) -> CoreResult<()> {
        let entry = table
            .entry(param_id)
            .ok_or_else(|| alias_err(param_id, "registered ParamId", "unregistered"))?;
        if grad.len() != entry.len {
            return Err(alias_err(
                param_id,
                format!("grad len {}", entry.len),
                format!("grad len {}", grad.len()),
            ));
        }
        if grad.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient passed to AliasAwareGradCollector",
            ));
        }
        if matches!(entry.ownership, ParamOwnership::Frozen) {
            return Ok(());
        }
        let cid = entry.canonical_storage_id;
        let label = match &entry.ownership {
            ParamOwnership::SharedAlias { alias_group } => Some(alias_group.clone()),
            ParamOwnership::Owned | ParamOwnership::Frozen => None,
        };
        self.alias_labels.entry(cid).or_insert(label);
        let slot = self
            .grads
            .entry(cid)
            .or_insert_with(|| vec![0.0_f32; entry.len]);
        for (dst, &g) in slot.iter_mut().zip(grad.iter()) {
            *dst += g;
        }
        *self.visits.entry(cid).or_insert(0) += 1;
        Ok(())
    }

    /// Emits each touched canonical trainable parameter exactly once with its summed gradient.
    #[must_use]
    pub fn finalize_updates(&self) -> Vec<CanonicalGradUpdate> {
        self.grads
            .iter()
            .map(|(&cid, g)| CanonicalGradUpdate {
                canonical_param_id: cid,
                alias_group: self.alias_labels.get(&cid).cloned().flatten(),
                visit_count: self.visits.get(&cid).copied().unwrap_or(0),
                grad: g.clone(),
            })
            .collect()
    }

    /// Applies one SGD + momentum optimizer update per canonical trainable parameter,
    /// guaranteeing shared parameters update optimizer state ONCE and frozen parameters
    /// remain byte-identical.
    pub fn apply_single_step_momentum_sgd(
        &self,
        table: &ParamAliasTable,
        weights: &mut BTreeMap<ParamId, Vec<f32>>,
        moments: &mut BTreeMap<ParamId, (Vec<f32>, Vec<f32>)>,
        active_steps: &mut BTreeMap<ParamId, u64>,
        lr: f32,
        beta1: f32,
    ) -> CoreResult<usize> {
        if !lr.is_finite() || lr <= 0.0 || !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
            return Err(CoreError::Config(
                "invalid lr or beta1 for alias optimizer step",
            ));
        }
        let updates = self.finalize_updates();
        let mut updated_groups = 0_usize;
        for upd in &updates {
            if table.is_frozen(upd.canonical_param_id) {
                return Err(alias_err(
                    upd.canonical_param_id,
                    "trainable canonical storage",
                    "attempted optimizer step on frozen parameter",
                ));
            }
            let w = weights.get_mut(&upd.canonical_param_id).ok_or_else(|| {
                alias_err(
                    upd.canonical_param_id,
                    "weights present for canonical storage",
                    "missing weights",
                )
            })?;
            if w.len() != upd.grad.len() {
                return Err(alias_err(
                    upd.canonical_param_id,
                    format!("weights len {}", upd.grad.len()),
                    format!("weights len {}", w.len()),
                ));
            }
            let (m, v) = moments
                .entry(upd.canonical_param_id)
                .or_insert_with(|| (vec![0.0_f32; w.len()], vec![0.0_f32; w.len()]));
            for i in 0..w.len() {
                let g = upd.grad[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta1 * v[i] + (1.0 - beta1) * g * g;
                w[i] -= lr * m[i];
            }
            *active_steps.entry(upd.canonical_param_id).or_insert(0) += 1;
            updated_groups += 1;
        }
        table.verify_no_frozen_drift(weights, moments)?;
        Ok(updated_groups)
    }

    pub fn zero_grad(&mut self) {
        self.grads.clear();
        self.visits.clear();
        self.alias_labels.clear();
    }
}

impl Default for AliasAwareGradCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// Forward + backward for a linear projection `y = x @ W^T` (`x: [in_dim]`, `W: [out_dim, in_dim]`)
/// parameterized by `param_id`. Always computes and returns upstream `d_x` (even when `param_id`
/// is [`ParamOwnership::Frozen`]) while accumulating `d_w` only if `param_id` is trainable!
#[allow(clippy::too_many_arguments)]
pub fn linear_projection_fwd_bwd(
    table: &ParamAliasTable,
    collector: &mut AliasAwareGradCollector,
    param_id: ParamId,
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    d_y: &[f32],
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    if in_dim == 0
        || out_dim == 0
        || x.len() != in_dim
        || w.len() != out_dim * in_dim
        || d_y.len() != out_dim
    {
        return Err(CoreError::InvalidLayout(
            "linear_projection_fwd_bwd shape mismatch",
        ));
    }
    let mut y = vec![0.0_f32; out_dim];
    for o in 0..out_dim {
        let mut s = 0.0_f32;
        for i in 0..in_dim {
            s += w[o * in_dim + i] * x[i];
        }
        y[o] = s;
    }
    // Always propagate d_x = W^T @ d_y even when param_id is Frozen!
    let mut d_x = vec![0.0_f32; in_dim];
    for o in 0..out_dim {
        let go = d_y[o];
        for i in 0..in_dim {
            d_x[i] += go * w[o * in_dim + i];
        }
    }
    let mut d_w = vec![0.0_f32; out_dim * in_dim];
    for o in 0..out_dim {
        let go = d_y[o];
        for i in 0..in_dim {
            d_w[o * in_dim + i] = go * x[i];
        }
    }
    collector.accumulate_visit(table, param_id, &d_w)?;
    Ok((y, d_x))
}

fn digest_f32_slice(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn digest_f32_pair(a: &[f32], b: &[f32]) -> String {
    let mut bytes = Vec::with_capacity((a.len() + b.len()) * 4 + 8);
    bytes.extend_from_slice(&(a.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(b.len() as u32).to_le_bytes());
    for &v in a {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &v in b {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn alias_err(
    param_id: ParamId,
    expected: impl Into<String>,
    actual: impl Into<String>,
) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::WeightAlias,
        "",
        None,
        Some(format!("param_{}", param_id.0)),
        expected,
        actual,
        "ensure parameter ownership, alias_group lengths, and frozen constraints match",
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::compose_tape::ComposeTapeCheckpoint;

    #[test]
    fn t_a3_03_pos() {
        let mut table = ParamAliasTable::new();
        // Register shared parameter across 2 alias handles (e.g. 2 passes / subnets sharing one group)
        let p_shared_a = ParamId(10);
        let p_shared_b = ParamId(11);
        table
            .register_shared(p_shared_a, "repeat_block_w", 4)
            .unwrap();
        table
            .register_shared(p_shared_b, "repeat_block_w", 4)
            .unwrap();
        assert_eq!(table.canonical_id(p_shared_b), Some(p_shared_a));

        // Upstream trainable owned parameter + downstream frozen parameter
        let p_up = ParamId(1);
        let p_frozen = ParamId(2);
        table.register_owned(p_up, 4).unwrap();
        let w_up = vec![0.4_f32, -0.2, 0.3, 0.5]; // [2, 2]
        let w_frozen = vec![0.7_f32, -0.5, 0.25, 0.8]; // [2, 2]
        let w_shared = vec![0.1_f32, 0.2, -0.3, 0.4];
        let frozen_m = vec![0.01_f32; 4];
        let frozen_v = vec![0.02_f32; 4];
        table
            .register_frozen(p_frozen, &w_frozen, Some((&frozen_m, &frozen_v)))
            .unwrap();

        let mut weights = BTreeMap::from([
            (p_up, w_up.clone()),
            (p_frozen, w_frozen.clone()),
            (p_shared_a, w_shared.clone()),
        ]);
        let mut moments = BTreeMap::from([(p_frozen, (frozen_m.clone(), frozen_v.clone()))]);
        let mut active_steps = BTreeMap::new();

        // Clone p_shared_a into independent p_clone (ParamId(20))
        let p_clone = ParamId(20);
        table
            .clone_parameter(p_shared_a, p_clone, &mut weights)
            .unwrap();
        assert_eq!(weights[&p_clone], w_shared);
        assert_eq!(table.canonical_id(p_clone), Some(p_clone));

        // Multi-visit accumulation on shared group (3 visits across p_shared_a and p_shared_b)
        let mut collector = AliasAwareGradCollector::new();
        let g1 = [0.2_f32, -0.1, 0.4, 0.3];
        let g2 = [0.5_f32, 0.3, -0.2, 0.1];
        let g3 = [-0.1_f32, 0.2, 0.3, -0.2];
        collector.accumulate_visit(&table, p_shared_a, &g1).unwrap();
        collector.accumulate_visit(&table, p_shared_b, &g2).unwrap();
        collector.accumulate_visit(&table, p_shared_a, &g3).unwrap();

        // Chain: x -> trainable(p_up) -> h -> frozen(p_frozen) -> y -> loss = sum(y * target_g)
        let x = [0.6_f32, -0.8];
        let d_y = [1.2_f32, -0.7];
        // Forward
        let mut h = vec![0.0_f32; 2];
        for o in 0..2 {
            for i in 0..2 {
                h[o] += weights[&p_up][o * 2 + i] * x[i];
            }
        }
        // Backward through frozen layer -> produces exact d_h, does NOT enqueue frozen grad
        let (_y, d_h) = linear_projection_fwd_bwd(
            &table,
            &mut collector,
            p_frozen,
            &h,
            &weights[&p_frozen],
            2,
            2,
            &d_y,
        )
        .unwrap();
        assert!(d_h.iter().any(|&v| v.abs() > 1e-4));
        // Backward through upstream trainable layer
        let (_h2, _d_x) = linear_projection_fwd_bwd(
            &table,
            &mut collector,
            p_up,
            &x,
            &weights[&p_up],
            2,
            2,
            &d_h,
        )
        .unwrap();

        // Check analytical gradient on p_up against finite differences through frozen layer!
        let updates = collector.finalize_updates();
        let up_upd = updates
            .iter()
            .find(|u| u.canonical_param_id == p_up)
            .unwrap();
        let eval_chain = |wu: &[f32]| -> f64 {
            let mut hh = [0.0_f64; 2];
            for o in 0..2 {
                for i in 0..2 {
                    hh[o] += f64::from(wu[o * 2 + i]) * f64::from(x[i]);
                }
            }
            let mut loss = 0.0_f64;
            for o in 0..2 {
                let mut yo = 0.0_f64;
                for i in 0..2 {
                    yo += f64::from(w_frozen[o * 2 + i]) * hh[i];
                }
                loss += yo * f64::from(d_y[o]);
            }
            loss
        };
        let eps = 1e-3_f32;
        for idx in 0..4 {
            let mut wp = w_up.clone();
            let mut wm = w_up.clone();
            wp[idx] += eps;
            wm[idx] -= eps;
            let fd = (eval_chain(&wp) - eval_chain(&wm)) / (2.0 * f64::from(eps));
            assert!((f64::from(up_upd.grad[idx]) - fd).abs() < 1e-4);
        }

        // Verify shared group summed all 3 visits and updates optimizer ONCE
        let shared_upd = updates
            .iter()
            .find(|u| u.canonical_param_id == p_shared_a)
            .unwrap();
        assert_eq!(shared_upd.visit_count, 3);
        for i in 0..4 {
            let expected = g1[i] + g2[i] + g3[i];
            assert!((shared_upd.grad[i] - expected).abs() < 1e-6);
        }

        let updated = collector
            .apply_single_step_momentum_sgd(
                &table,
                &mut weights,
                &mut moments,
                &mut active_steps,
                0.1,
                0.9,
            )
            .unwrap();
        assert_eq!(updated, 2); // p_up and p_shared_a ONLY (not p_frozen, not untouched p_clone!)
        assert_eq!(active_steps[&p_shared_a], 1);
        assert_eq!(active_steps[&p_up], 1);
        assert!(!active_steps.contains_key(&p_frozen));
        assert!(!active_steps.contains_key(&p_clone));

        // Clone remains completely independent from updated p_shared_a
        assert_eq!(weights[&p_clone], w_shared);
        assert_ne!(weights[&p_shared_a], weights[&p_clone]);

        // Frozen weights and moments are bit-for-bit identical!
        assert_eq!(
            weights[&p_frozen]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            w_frozen.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(moments[&p_frozen].0, frozen_m);
        assert_eq!(moments[&p_frozen].1, frozen_v);
    }

    #[test]
    fn t_a3_03_neg() {
        let mut table = ParamAliasTable::new();
        // Reject empty alias group
        assert_eq!(
            table
                .register_shared(ParamId(1), "", 4)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );

        // Reject conflicting length in same alias group
        table.register_shared(ParamId(1), "grp_a", 4).unwrap();
        assert_eq!(
            table
                .register_shared(ParamId(2), "grp_a", 8)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );

        // Reject conflicting re-registration of same ParamId
        assert_eq!(
            table
                .register_owned(ParamId(1), 4)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );

        // Reject frozen weight drift (even 1 ULP) and moment drift
        let p_f = ParamId(9);
        let w_f = vec![1.0_f32, 2.0, 3.0, 4.0];
        let m_f = vec![0.1_f32; 4];
        let v_f = vec![0.2_f32; 4];
        table
            .register_frozen(p_f, &w_f, Some((&m_f, &v_f)))
            .unwrap();

        let mut weights = BTreeMap::from([(p_f, w_f.clone())]);
        let mut moments = BTreeMap::from([(p_f, (m_f.clone(), v_f.clone()))]);
        table.verify_no_frozen_drift(&weights, &moments).unwrap();

        weights.get_mut(&p_f).unwrap()[0] = f32::from_bits(w_f[0].to_bits() + 1);
        assert_eq!(
            table
                .verify_no_frozen_drift(&weights, &moments)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );
        weights.insert(p_f, w_f);
        moments.get_mut(&p_f).unwrap().0[0] += 1e-6;
        assert_eq!(
            table
                .verify_no_frozen_drift(&weights, &moments)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );

        // Reject checkpoint binding mismatch (wrong graph/plan/signature AND wrong tensor length)
        let tmp = std::env::temp_dir().join(format!("tv_a3_03_neg_{}.json", std::process::id()));
        let ckpt = ComposeTapeCheckpoint {
            graph_semantic_digest: "graph-aaa".to_string(),
            plan_digest: "plan-111".to_string(),
            checkpoint_signature: "sig-xxx".to_string(),
            step: 3,
            params: BTreeMap::from([
                ("grp_a".to_string(), vec![0.0_f32; 4]),
                ("frozen_w".to_string(), vec![1.0_f32; 3]), // wrong length!
            ]),
        };
        ckpt.save_json(&tmp).unwrap();
        assert_eq!(
            ComposeTapeCheckpoint::load_verified(&tmp, "graph-bbb", "sig-xxx")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
        let names = BTreeMap::from([
            (ParamId(1), "grp_a".to_string()),
            (p_f, "frozen_w".to_string()),
        ]);
        assert_eq!(
            table
                .verify_checkpoint_bindings(&ckpt.params, &names)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
        let _ = std::fs::remove_file(&tmp);
    }
}
