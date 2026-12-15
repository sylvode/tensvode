// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! CPU-only structural subset of the component's adjacent-nibble Q4_0 layout.
//! This is not the GGUF split-half layout. No GGUF data is read or written here.

use super::{Q4_0Matrix, SparseQuantizedMoeLayer};
use tensvode_core_error::{CoreError, CoreResult};

/// An independently owned compact layer. A slot is private and distinct from its
/// source ID. Keep lists reference the original layer, never a previous subset.
#[derive(Clone, Debug)]
pub struct Q4Subset {
    compact: SparseQuantizedMoeLayer,
    source_ids: Vec<usize>,
}

impl Q4Subset {
    /// Copy only the kept routed experts and their router rows, in caller order.
    /// Both lists must be duplicate-free. Every protected ID must be kept.
    /// The shared branch is always copied intact and never consumes a routed slot.
    /// Validates the complete source, including experts that will be removed.
    pub fn build(
        source: &SparseQuantizedMoeLayer,
        keep: &[usize],
        protected: &[usize],
    ) -> CoreResult<Self> {
        let n = source.experts.len();
        let h = source.hidden_dim;
        if h == 0 || source.top_k == 0 || source.top_k > keep.len() || keep.len() > n {
            return Err(CoreError::Config(
                "Q4Subset requires h>0 and 1 <= k <= kept <= experts",
            ));
        }
        let mut seen = vec![false; n];
        for &id in keep {
            if id >= n || seen[id] {
                return Err(CoreError::Config("Q4Subset invalid or duplicate kept ID"));
            }
            seen[id] = true;
        }
        for &id in protected {
            if id >= n || !seen[id] {
                return Err(CoreError::Config(
                    "Q4Subset missing or duplicate protected ID",
                ));
            }
            seen[id] = false;
        }
        validate_source(source)?;

        // checked n*h and keep.len() <= n guarantee all slice boundaries.
        let mut router_weight = Vec::with_capacity(keep.len() * h);
        let mut experts = Vec::with_capacity(keep.len());
        for &id in keep {
            router_weight.extend_from_slice(&source.router_weight[id * h..(id + 1) * h]);
            experts.push(source.experts[id].clone());
        }
        Ok(Self {
            compact: SparseQuantizedMoeLayer {
                router_weight,
                experts,
                shared_expert: source.shared_expert.clone(),
                hidden_dim: h,
                top_k: source.top_k,
            },
            source_ids: keep.to_vec(),
        })
    }

    /// Map from compact physical slots to the original layer's expert IDs.
    #[must_use]
    pub fn source_ids(&self) -> &[usize] {
        &self.source_ids
    }

    /// Q4 block payload only, excluding router, shared branch, mapping and allocator overhead.
    #[must_use]
    pub fn routed_q4_bytes(&self) -> usize {
        self.compact.experts.iter().map(|e| e.storage_bytes()).sum()
    }

    /// Top-k over the retained experts, returning original IDs in reduction order.
    /// Ties always use original IDs independently of the physical ordering.
    pub fn forward_token(&self, x: &[f32]) -> CoreResult<(Vec<f32>, Vec<usize>)> {
        finite(x)?;
        let (output, ids) = self.compact.forward_with_ids(x, Some(&self.source_ids))?;
        finite(&output)?;
        Ok((output, ids))
    }
}

pub(super) fn finite(data: &[f32]) -> CoreResult<()> {
    if data.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite Q4Subset value"));
    }
    Ok(())
}

fn validate_matrix(matrix: &Q4_0Matrix, rows: usize, cols: usize) -> CoreResult<()> {
    if rows == 0
        || cols == 0
        || matrix.in_features != cols
        || matrix.out_features != rows
        || rows.checked_mul(Q4_0Matrix::blocks_per_row(cols)) != Some(matrix.blocks.len())
    {
        return Err(CoreError::InvalidLayout(
            "Q4Subset invalid projection shape or block count",
        ));
    }
    if matrix.blocks.iter().any(|block| !block.scale().is_finite()) {
        return Err(CoreError::NumericalFault("non-finite Q4Subset block scale"));
    }
    Ok(())
}

fn validate_source(source: &SparseQuantizedMoeLayer) -> CoreResult<()> {
    let h = source.hidden_dim;
    if h.checked_mul(source.experts.len()) != Some(source.router_weight.len()) {
        return Err(CoreError::InvalidLayout("Q4Subset invalid router shape"));
    }
    finite(&source.router_weight)?;
    for expert in &source.experts {
        let d = expert.gate_proj.out_features;
        validate_matrix(&expert.gate_proj, d, h)?;
        validate_matrix(&expert.up_proj, d, h)?;
        validate_matrix(&expert.down_proj, h, d)?;
    }
    if let Some(shared) = &source.shared_expert {
        if shared.hidden_dim != h
            || shared.intermediate_dim == 0
            || shared.shared_expert_gate.len() != h
        {
            return Err(CoreError::InvalidLayout(
                "Q4Subset invalid shared expert or gate",
            ));
        }
        finite(&shared.shared_expert_gate)?;
        for weights in [&shared.gate_proj, &shared.up_proj, &shared.down_proj] {
            if h.checked_mul(shared.intermediate_dim) != Some(weights.len()) {
                return Err(CoreError::InvalidLayout(
                    "Q4Subset invalid shared projection",
                ));
            }
            finite(weights)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
