//! CUDA DS41 single-GPU segmented & full-graph coverage classification (`U17`, `graph-coverage.json`).
//!
//! Strictly distinguishes:
//! - `G0Eager` (no graph capture),
//! - `G1SegmentedLayer` (1 layer or contiguous slice captured),
//! - `G2FullForward` (every model layer captured using real device primitives, stable workspace &
//!   router pointers, zero host fallback and zero fake closures).

use tensvode_core_error::{CoreError, CoreResult};

/// Formal CUDA graph execution coverage tier (`U17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphCaptureTier {
    G0Eager,
    G1SegmentedLayer,
    G2FullForward,
}

/// Per-layer capture evidence for a single-GPU DS41 CUDA graph (`U17`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerCaptureBoundary {
    pub layer_idx: usize,
    pub captured: bool,
    pub used_real_device_primitives: bool,
    pub fallback_occurred: bool,
    pub workspace_addr_stable: bool,
    pub router_addr_stable: bool,
}

/// Coverage receipt emitted for single-layer, segmented, or full-forward CUDA graph runs (`U17`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41GraphCoverageReceipt {
    pub tier: GraphCaptureTier,
    pub total_layers: usize,
    pub captured_layers: Vec<usize>,
    pub uncaptured_or_fallback_layers: Vec<usize>,
    pub eligible_as_full_graph: bool,
    pub rejection_reason: Option<String>,
}

/// Classifies real CUDA graph coverage, rejecting fake closures and partial/fallback runs from
/// ever claiming `G2FullForward` (`U17`).
pub fn classify_ds41_graph_coverage(
    total_layers: usize,
    boundaries: &[LayerCaptureBoundary],
) -> CoreResult<Ds41GraphCoverageReceipt> {
    if total_layers == 0 {
        return Err(CoreError::Config("total_layers must be > 0"));
    }
    let mut captured_layers = Vec::new();
    let mut bad_layers = Vec::new();
    let mut fake_closure_detected = false;
    let mut unstable_ptr_detected = false;

    for b in boundaries {
        if b.layer_idx >= total_layers {
            return Err(CoreError::InvalidLayout(
                "LayerCaptureBoundary layer_idx >= total_layers",
            ));
        }
        if !b.used_real_device_primitives {
            fake_closure_detected = true;
            bad_layers.push(b.layer_idx);
            continue;
        }
        if !b.workspace_addr_stable || !b.router_addr_stable {
            unstable_ptr_detected = true;
            bad_layers.push(b.layer_idx);
            continue;
        }
        if b.captured && !b.fallback_occurred {
            captured_layers.push(b.layer_idx);
        } else {
            bad_layers.push(b.layer_idx);
        }
    }

    captured_layers.sort_unstable();
    captured_layers.dedup();
    bad_layers.sort_unstable();
    bad_layers.dedup();

    if fake_closure_detected {
        return Ok(Ds41GraphCoverageReceipt {
            tier: GraphCaptureTier::G0Eager,
            total_layers,
            captured_layers: Vec::new(),
            uncaptured_or_fallback_layers: bad_layers,
            eligible_as_full_graph: false,
            rejection_reason: Some(
                "fake host closure cannot masquerade as CUDA graph capture".to_string(),
            ),
        });
    }
    if unstable_ptr_detected {
        return Ok(Ds41GraphCoverageReceipt {
            tier: GraphCaptureTier::G0Eager,
            total_layers,
            captured_layers: Vec::new(),
            uncaptured_or_fallback_layers: bad_layers,
            eligible_as_full_graph: false,
            rejection_reason: Some(
                "dynamic/unstable workspace or router device pointer invalidates graph capture"
                    .to_string(),
            ),
        });
    }

    if captured_layers.is_empty() {
        return Ok(Ds41GraphCoverageReceipt {
            tier: GraphCaptureTier::G0Eager,
            total_layers,
            captured_layers,
            uncaptured_or_fallback_layers: bad_layers,
            eligible_as_full_graph: false,
            rejection_reason: Some("zero layers captured on device".to_string()),
        });
    }

    let full = captured_layers.len() == total_layers && bad_layers.is_empty();
    Ok(Ds41GraphCoverageReceipt {
        tier: if full {
            GraphCaptureTier::G2FullForward
        } else {
            GraphCaptureTier::G1SegmentedLayer
        },
        total_layers,
        captured_layers,
        uncaptured_or_fallback_layers: bad_layers,
        eligible_as_full_graph: full,
        rejection_reason: if full {
            None
        } else {
            Some("partial or fallback layers present; classified as G1SegmentedLayer".to_string())
        },
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_layer(idx: usize, captured: bool, real: bool, fb: bool) -> LayerCaptureBoundary {
        LayerCaptureBoundary {
            layer_idx: idx,
            captured,
            used_real_device_primitives: real,
            fallback_occurred: fb,
            workspace_addr_stable: true,
            router_addr_stable: true,
        }
    }

    #[test]
    fn u17_separates_single_segmented_and_full_graph_and_rejects_fake_closures_and_fallbacks() {
        // 1. Single layer captured -> G1SegmentedLayer, NOT full.
        let single = classify_ds41_graph_coverage(4, &[mk_layer(0, true, true, false)]).unwrap();
        assert_eq!(single.tier, GraphCaptureTier::G1SegmentedLayer);
        assert!(!single.eligible_as_full_graph);

        // 2. Full 4/4 real device layers -> G2FullForward.
        let full_b: Vec<_> = (0..4).map(|l| mk_layer(l, true, true, false)).collect();
        let full = classify_ds41_graph_coverage(4, &full_b).unwrap();
        assert_eq!(full.tier, GraphCaptureTier::G2FullForward);
        assert!(full.eligible_as_full_graph);

        // 3. Fallback on 1 layer downgrades to G1SegmentedLayer.
        let mut with_fb = full_b.clone();
        with_fb[2].fallback_occurred = true;
        let fb_rep = classify_ds41_graph_coverage(4, &with_fb).unwrap();
        assert_eq!(fb_rep.tier, GraphCaptureTier::G1SegmentedLayer);
        assert!(!fb_rep.eligible_as_full_graph);
        assert_eq!(fb_rep.uncaptured_or_fallback_layers, vec![2]);

        // 4. Fake closure (!used_real_device_primitives) -> rejected as G0Eager!
        let fake_b: Vec<_> = (0..4).map(|l| mk_layer(l, true, false, false)).collect();
        let fake = classify_ds41_graph_coverage(4, &fake_b).unwrap();
        assert_eq!(fake.tier, GraphCaptureTier::G0Eager);
        assert!(!fake.eligible_as_full_graph);
    }
}
