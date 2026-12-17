//! DeepSeek-V4.1 Flash (`deepseek_v41_flash`) structural attention, cross-layer dependency,
//! Hyper-Connection stream, DSpark tap, and splice-safety IR (`Q07`, `Q69`, `DS.3`).

use std::collections::BTreeSet;

use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::graph::ComposeFamilyId;

/// Canonical DeepSeek-V4.1 Flash backbone depth (`L0..=L39`).
pub const DS41_NUM_LAYERS: usize = 40;
/// Sliding-window attention RoPE base frequency on `L0..=L1` (YaRN disabled).
pub const DS41_SWA_ROPE_THETA: u64 = 10_000;
/// YaRN-extended RoPE base frequency on compressed and secondary-index layers (`L2..=L39`).
pub const DS41_YARN_ROPE_THETA: u64 = 160_000;
/// Candidate block shortlist width emitted by `L20` (`top-2048`, newest visible block forced `+inf`).
pub const DS41_CANDIDATE_TOP_K: usize = 2_048;
/// Multi-stream Hyper-Connection width (`4` staggered pre-mix streams).
pub const DS41_HC_STREAMS: usize = 4;
/// Backbone layers tapped by the 3-layer DSpark speculative MTP draft head.
pub const DS41_DSPARK_TAP_LAYERS: [usize; 3] = [37, 38, 39];
/// All 8 cross-layer dependency source layers whose removal or unrebound replacement breaks closure.
pub const DS41_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// Layers hosting Engram conditional memory tables (`L1` and `L14`).
pub const DS41_ENGRAM_LAYERS: [usize; 2] = [1, 14];
/// Secondary indexer layers reusing `L20` `index_k` and candidate blocks without compressor or `wk`/`k_norm`.
pub const DS41_SECONDARY_INDEX_LAYERS: [usize; 4] = [24, 28, 32, 36];

/// Exact DeepSeek-V4.1 Flash per-layer attention topology class (`DS.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ds41AttentionClass {
    /// `L0, L1`: sliding-window attention only (`ratio = 0`, `theta = 10000`, `yarn = false`).
    SwaOnlyL0L1,
    /// `L2, L8, L14`: FP32 ratio-2 compressor + `wgate` + full indexer + YaRN (`theta = 160000`).
    CompressedRatio2WithWgate,
    /// `L20`: BF16 ratio-1 compressor (NO `wgate`) + full indexer + `top-2048` candidate blocks
    /// with the newest visible block forced to `+inf`.
    CompressedRatio1CandGenL20,
    /// `L24, L28, L32, L36`: NO compressor, NO `wk`/`k_norm`, reuses `L20` `index_k` & candidates.
    SharedKeySecondaryIndex,
    /// Non-source consumer layer reusing upstream compressed KV and sparse selection masks.
    ConsumerReuseLayer {
        kv_source_layer: usize,
        mask_source_layer: usize,
    },
}

impl Ds41AttentionClass {
    /// Returns the canonical attention class for physical layer `0..40`, or `None` if out of range.
    #[must_use]
    pub const fn for_canonical_layer(layer: usize) -> Option<Self> {
        match layer {
            0 | 1 => Some(Self::SwaOnlyL0L1),
            2 | 8 | 14 => Some(Self::CompressedRatio2WithWgate),
            3..=7 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 2,
                mask_source_layer: 2,
            }),
            9..=13 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 8,
                mask_source_layer: 8,
            }),
            15..=19 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 14,
                mask_source_layer: 14,
            }),
            20 => Some(Self::CompressedRatio1CandGenL20),
            21..=23 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 20,
                mask_source_layer: 20,
            }),
            24 | 28 | 32 | 36 => Some(Self::SharedKeySecondaryIndex),
            25..=27 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 20,
                mask_source_layer: 24,
            }),
            29..=31 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 20,
                mask_source_layer: 28,
            }),
            33..=35 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 20,
                mask_source_layer: 32,
            }),
            37..=39 => Some(Self::ConsumerReuseLayer {
                kv_source_layer: 20,
                mask_source_layer: 36,
            }),
            _ => None,
        }
    }

    /// Effective KV compression ratio (`0` for SWA `L0..1`, `2` for `L2..19`, `1` for `L20..39`).
    #[must_use]
    pub const fn compress_ratio(self) -> u8 {
        match self {
            Self::SwaOnlyL0L1 => 0,
            Self::CompressedRatio2WithWgate => 2,
            Self::CompressedRatio1CandGenL20 | Self::SharedKeySecondaryIndex => 1,
            Self::ConsumerReuseLayer {
                kv_source_layer, ..
            } => match kv_source_layer {
                2 | 8 | 14 => 2,
                20 => 1,
                _ => 0,
            },
        }
    }

    /// RoPE base frequency (`10_000` on SWA `L0..=L1`, `160_000` with YaRN on `L2..=L39`).
    #[must_use]
    pub const fn rope_theta(self) -> u64 {
        match self {
            Self::SwaOnlyL0L1 => DS41_SWA_ROPE_THETA,
            Self::CompressedRatio2WithWgate
            | Self::CompressedRatio1CandGenL20
            | Self::SharedKeySecondaryIndex
            | Self::ConsumerReuseLayer { .. } => DS41_YARN_ROPE_THETA,
        }
    }

    /// Whether YaRN long-context RoPE scaling is enabled.
    #[must_use]
    pub const fn yarn_enabled(self) -> bool {
        !matches!(self, Self::SwaOnlyL0L1)
    }

    /// Compressor storage/compute dtype (`FP32` on `L2,8,14`, `BF16` on `L20`, `None` otherwise).
    #[must_use]
    pub const fn compressor_dtype(self) -> Option<DType> {
        match self {
            Self::CompressedRatio2WithWgate => Some(DType::FP32),
            Self::CompressedRatio1CandGenL20 => Some(DType::BF16),
            Self::SwaOnlyL0L1 | Self::SharedKeySecondaryIndex | Self::ConsumerReuseLayer { .. } => {
                None
            }
        }
    }

    /// Whether this layer carries the `wgate` compressor gate projection (`L2, L8, L14` only).
    #[must_use]
    pub const fn has_wgate(self) -> bool {
        matches!(self, Self::CompressedRatio2WithWgate)
    }

    /// Whether this layer owns a full primary indexer (`L2, L8, L14, L20`).
    #[must_use]
    pub const fn has_full_indexer(self) -> bool {
        matches!(
            self,
            Self::CompressedRatio2WithWgate | Self::CompressedRatio1CandGenL20
        )
    }

    /// Whether this layer carries its own `wk` and `k_norm` indexer key projections.
    /// Explicitly `false` on `SharedKeySecondaryIndex` (`L24, L28, L32, L36`), which reuses `L20` `index_k`.
    #[must_use]
    pub const fn has_wk_knorm(self) -> bool {
        self.has_full_indexer()
    }

    /// Candidate block shortlist size (`Some(2048)` on `L20`).
    #[must_use]
    pub const fn candidate_top_k(self) -> Option<usize> {
        match self {
            Self::CompressedRatio1CandGenL20 => Some(DS41_CANDIDATE_TOP_K),
            _ => None,
        }
    }

    /// Whether the newest visible block score is forced to `+inf` before top-k selection (`L20`).
    #[must_use]
    pub const fn forces_newest_visible_block_pos_inf(self) -> bool {
        matches!(self, Self::CompressedRatio1CandGenL20)
    }

    /// Whether this attention class acts as a cross-layer source producer (`L2,8,14,20,24,28,32,36`).
    #[must_use]
    pub const fn is_source_layer(self) -> bool {
        matches!(
            self,
            Self::CompressedRatio2WithWgate
                | Self::CompressedRatio1CandGenL20
                | Self::SharedKeySecondaryIndex
        )
    }
}

/// Per-layer structural annotation inside [`Ds41TopologySpec`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ds41LayerSpec {
    pub layer: usize,
    pub attention_class: Ds41AttentionClass,
    pub has_engram: bool,
    pub has_dspark_tap: bool,
}

/// Explicit directed cross-layer compressed KV producer -> consumer edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CompressedKvEdge {
    pub source_layer: usize,
    pub consumer_layers: Vec<usize>,
    pub compress_ratio: u8,
    pub compressor_dtype: DType,
    pub has_wgate: bool,
}

/// Explicit directed indexer-key (`index_k`) reuse edge (`L20 -> L24, L28, L32, L36`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexerKeyEdge {
    pub source_layer: usize,
    pub consumer_layers: Vec<usize>,
    pub reuses_index_k: bool,
    pub omits_wk_knorm: bool,
}

/// Explicit directed sparse candidate/selection mask edge between attention source and consumer layers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CandidateMaskEdge {
    pub source_layer: usize,
    pub consumer_layers: Vec<usize>,
    pub candidate_top_k: Option<usize>,
    pub newest_visible_block_forced_pos_inf: bool,
    pub is_secondary_refinement: bool,
}

/// Final Hyper-Connection multi-stream collapse point in DeepSeek-V4.1 Flash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HcCollapseSite {
    /// Collapses the 4 staggered pre-mix Hyper-Connection streams immediately before `L39` FFN.
    L39FfnPre,
}

/// Multi-stream Hyper-Connection stream port and DSpark draft tap specification.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HcStreamPort {
    pub streams: usize,
    pub staggered_pre_mix: bool,
    pub final_collapse: HcCollapseSite,
    pub dspark_tap_layers: Vec<usize>,
}

/// Exact site where MoE routing scalar weights multiply expert activations (`DS.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RouteWeightSite {
    /// Apply unbiased route weight `w_i` to SwiGLU intermediate BEFORE `down_proj` input cast/quant.
    BeforeDownCast,
    /// Invalid post-`down_proj` weighting site (rejected by DS.3 validation).
    AfterDownProj,
}

/// Structural splice edit checked by [`check_splice_layer_impact`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ds41SpliceOperation {
    /// Removes a physical layer from the backbone.
    RemoveLayer { layer: usize },
    /// Replaces a physical layer, declaring whether all outgoing cross-layer edges are rebound
    /// and whether the source attention class contract is preserved.
    ReplaceLayer {
        layer: usize,
        rebound_outgoing_edges: bool,
        preserves_attention_class: bool,
    },
}

/// Complete DeepSeek-V4.1 Flash structural topology IR (`Q07`, `Q69`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41TopologySpec {
    pub family: ComposeFamilyId,
    pub num_layers: usize,
    pub layers: Vec<Ds41LayerSpec>,
    pub compressed_kv_edges: Vec<CompressedKvEdge>,
    pub indexer_key_edges: Vec<IndexerKeyEdge>,
    pub candidate_mask_edges: Vec<CandidateMaskEdge>,
    pub hc_stream_port: HcStreamPort,
    pub route_weight_site: RouteWeightSite,
}

impl Ds41TopologySpec {
    /// Builds the authoritative 40-layer DeepSeek-V4.1 Flash topology (`L0..=L39`).
    #[must_use]
    pub fn canonical_v41_flash() -> Self {
        let mut layers = Vec::with_capacity(DS41_NUM_LAYERS);
        for layer in 0..DS41_NUM_LAYERS {
            let attention_class = Ds41AttentionClass::for_canonical_layer(layer)
                .unwrap_or(Ds41AttentionClass::SwaOnlyL0L1);
            layers.push(Ds41LayerSpec {
                layer,
                attention_class,
                has_engram: DS41_ENGRAM_LAYERS.contains(&layer),
                has_dspark_tap: DS41_DSPARK_TAP_LAYERS.contains(&layer),
            });
        }

        let compressed_kv_edges = vec![
            CompressedKvEdge {
                source_layer: 2,
                consumer_layers: (3..=7).collect(),
                compress_ratio: 2,
                compressor_dtype: DType::FP32,
                has_wgate: true,
            },
            CompressedKvEdge {
                source_layer: 8,
                consumer_layers: (9..=13).collect(),
                compress_ratio: 2,
                compressor_dtype: DType::FP32,
                has_wgate: true,
            },
            CompressedKvEdge {
                source_layer: 14,
                consumer_layers: (15..=19).collect(),
                compress_ratio: 2,
                compressor_dtype: DType::FP32,
                has_wgate: true,
            },
            CompressedKvEdge {
                source_layer: 20,
                consumer_layers: (21..=39).collect(),
                compress_ratio: 1,
                compressor_dtype: DType::BF16,
                has_wgate: false,
            },
        ];

        let indexer_key_edges = vec![IndexerKeyEdge {
            source_layer: 20,
            consumer_layers: DS41_SECONDARY_INDEX_LAYERS.to_vec(),
            reuses_index_k: true,
            omits_wk_knorm: true,
        }];

        let candidate_mask_edges = vec![
            CandidateMaskEdge {
                source_layer: 2,
                consumer_layers: (3..=7).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: false,
            },
            CandidateMaskEdge {
                source_layer: 8,
                consumer_layers: (9..=13).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: false,
            },
            CandidateMaskEdge {
                source_layer: 14,
                consumer_layers: (15..=19).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: false,
            },
            CandidateMaskEdge {
                source_layer: 20,
                consumer_layers: vec![21, 22, 23, 24, 28, 32, 36],
                candidate_top_k: Some(DS41_CANDIDATE_TOP_K),
                newest_visible_block_forced_pos_inf: true,
                is_secondary_refinement: false,
            },
            CandidateMaskEdge {
                source_layer: 24,
                consumer_layers: (25..=27).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: true,
            },
            CandidateMaskEdge {
                source_layer: 28,
                consumer_layers: (29..=31).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: true,
            },
            CandidateMaskEdge {
                source_layer: 32,
                consumer_layers: (33..=35).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: true,
            },
            CandidateMaskEdge {
                source_layer: 36,
                consumer_layers: (37..=39).collect(),
                candidate_top_k: None,
                newest_visible_block_forced_pos_inf: false,
                is_secondary_refinement: true,
            },
        ];

        Self {
            family: ComposeFamilyId::DeepSeekV41Flash,
            num_layers: DS41_NUM_LAYERS,
            layers,
            compressed_kv_edges,
            indexer_key_edges,
            candidate_mask_edges,
            hc_stream_port: HcStreamPort {
                streams: DS41_HC_STREAMS,
                staggered_pre_mix: true,
                final_collapse: HcCollapseSite::L39FfnPre,
                dspark_tap_layers: DS41_DSPARK_TAP_LAYERS.to_vec(),
            },
            route_weight_site: RouteWeightSite::BeforeDownCast,
        }
    }

    /// Returns all sorted, deduplicated downstream consumer layers depending on `source_layer`.
    #[must_use]
    pub fn dependent_layers(&self, source_layer: usize) -> Vec<usize> {
        let mut deps = BTreeSet::new();
        for edge in &self.compressed_kv_edges {
            if edge.source_layer == source_layer {
                deps.extend(edge.consumer_layers.iter().copied());
            }
        }
        for edge in &self.indexer_key_edges {
            if edge.source_layer == source_layer {
                deps.extend(edge.consumer_layers.iter().copied());
            }
        }
        for edge in &self.candidate_mask_edges {
            if edge.source_layer == source_layer {
                deps.extend(edge.consumer_layers.iter().copied());
            }
        }
        deps.into_iter().collect()
    }
}

fn verify_strictly_forward_edges(
    label: &str,
    source_layer: usize,
    consumers: &[usize],
    num_layers: usize,
) -> CoreResult<()> {
    if source_layer >= num_layers {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_ds41_topology",
            format!("{label} source layer {source_layer} >= num_layers {num_layers}"),
        ));
    }
    let mut seen = BTreeSet::new();
    for &c in consumers {
        if c >= num_layers || c <= source_layer {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!("{label} edge L{source_layer}->L{c} is out-of-range or non-forward"),
            ));
        }
        if !seen.insert(c) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_ds41_topology",
                format!("{label} edge L{source_layer} contains duplicate consumer L{c}"),
            ));
        }
    }
    Ok(())
}

/// Strictly validates a [`Ds41TopologySpec`] against every DS.3 / Q69 invariant.
pub fn validate_ds41_topology(spec: &Ds41TopologySpec) -> CoreResult<()> {
    if spec.family != ComposeFamilyId::DeepSeekV41Flash {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_ds41_topology",
            format!(
                "DeepSeek-V4.1 topology requires family `deepseek_v41_flash`, got `{}`",
                spec.family.as_str()
            ),
        ));
    }
    if spec.num_layers != DS41_NUM_LAYERS || spec.layers.len() != DS41_NUM_LAYERS {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_ds41_topology",
            format!(
                "DeepSeek-V4.1 Flash requires {DS41_NUM_LAYERS} layers, got num_layers={} len={}",
                spec.num_layers,
                spec.layers.len()
            ),
        ));
    }
    if spec.route_weight_site != RouteWeightSite::BeforeDownCast {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_ds41_topology",
            format!(
                "DeepSeek-V4.1 Flash requires RouteWeightSite::BeforeDownCast, got {:?}",
                spec.route_weight_site
            ),
        ));
    }

    // 1. Validate all 40 layer specs and exact DS.3 attention classes.
    for (idx, layer_spec) in spec.layers.iter().enumerate() {
        let Some(expected_class) = Ds41AttentionClass::for_canonical_layer(idx) else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_ds41_topology",
                format!("unexpected layer index {idx}"),
            ));
        };
        if layer_spec.layer != idx {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "validate_ds41_topology",
                format!(
                    "layer table out of order: slot {idx} has layer {}",
                    layer_spec.layer
                ),
            ));
        }
        if layer_spec.attention_class != expected_class {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "validate_ds41_topology",
                format!(
                    "L{idx} attention class mismatch: expected {expected_class:?}, got {:?}",
                    layer_spec.attention_class
                ),
            ));
        }
        if layer_spec.has_engram != DS41_ENGRAM_LAYERS.contains(&idx) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!("L{idx} Engram layer flag mismatch"),
            ));
        }
        if layer_spec.has_dspark_tap != DS41_DSPARK_TAP_LAYERS.contains(&idx) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!("L{idx} DSpark tap flag mismatch"),
            ));
        }
    }

    // 2. Validate exact compressed KV edges: L2->3..=7, L8->9..=13, L14->15..=19, L20->21..=39.
    if spec.compressed_kv_edges.len() != 4 {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            format!(
                "expected exactly 4 CompressedKvEdges (L2, L8, L14, L20), got {}",
                spec.compressed_kv_edges.len()
            ),
        ));
    }
    let expected_kv: [(usize, Vec<usize>, u8, DType, bool); 4] = [
        (2, (3..=7).collect(), 2, DType::FP32, true),
        (8, (9..=13).collect(), 2, DType::FP32, true),
        (14, (15..=19).collect(), 2, DType::FP32, true),
        (20, (21..=39).collect(), 1, DType::BF16, false),
    ];
    for edge in &spec.compressed_kv_edges {
        verify_strictly_forward_edges(
            "compressed_kv",
            edge.source_layer,
            &edge.consumer_layers,
            spec.num_layers,
        )?;
    }
    for (src, exp_consumers, exp_ratio, exp_dtype, exp_wgate) in &expected_kv {
        let Some(edge) = spec
            .compressed_kv_edges
            .iter()
            .find(|e| e.source_layer == *src)
        else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!("missing required CompressedKvEdge from source L{src}"),
            ));
        };
        let actual_set: BTreeSet<usize> = edge.consumer_layers.iter().copied().collect();
        let expected_set: BTreeSet<usize> = exp_consumers.iter().copied().collect();
        if actual_set != expected_set {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!(
                    "CompressedKvEdge L{src} consumers mismatch: expected {exp_consumers:?}, got {:?}",
                    edge.consumer_layers
                ),
            ));
        }
        if edge.compress_ratio != *exp_ratio
            || edge.compressor_dtype != *exp_dtype
            || edge.has_wgate != *exp_wgate
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "validate_ds41_topology",
                format!(
                    "CompressedKvEdge L{src} parameters mismatch: ratio={} dtype={:?} wgate={}",
                    edge.compress_ratio, edge.compressor_dtype, edge.has_wgate
                ),
            ));
        }
    }

    // 3. Validate exact IndexerKeyEdge: L20 -> [24, 28, 32, 36] with index_k reuse and no wk/k_norm.
    if spec.indexer_key_edges.len() != 1 {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            format!(
                "expected exactly 1 IndexerKeyEdge (L20), got {}",
                spec.indexer_key_edges.len()
            ),
        ));
    }
    for edge in &spec.indexer_key_edges {
        verify_strictly_forward_edges(
            "indexer_key",
            edge.source_layer,
            &edge.consumer_layers,
            spec.num_layers,
        )?;
    }
    let Some(idx_edge) = spec.indexer_key_edges.iter().find(|e| e.source_layer == 20) else {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            "missing required IndexerKeyEdge from L20 to secondary indexers [24, 28, 32, 36]",
        ));
    };
    let actual_idx_consumers: BTreeSet<usize> = idx_edge.consumer_layers.iter().copied().collect();
    let expected_idx_consumers: BTreeSet<usize> =
        DS41_SECONDARY_INDEX_LAYERS.iter().copied().collect();
    if actual_idx_consumers != expected_idx_consumers {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            format!(
                "IndexerKeyEdge L20 consumers mismatch: expected {:?}, got {:?}",
                DS41_SECONDARY_INDEX_LAYERS, idx_edge.consumer_layers
            ),
        ));
    }
    if !idx_edge.reuses_index_k || !idx_edge.omits_wk_knorm {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_ds41_topology",
            "IndexerKeyEdge L20->[24,28,32,36] must set reuses_index_k=true and omits_wk_knorm=true",
        ));
    }

    // 4. Validate CandidateMaskEdges across all 8 source layers.
    if spec.candidate_mask_edges.len() != 8 {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            format!(
                "expected exactly 8 CandidateMaskEdges, got {}",
                spec.candidate_mask_edges.len()
            ),
        ));
    }
    for edge in &spec.candidate_mask_edges {
        verify_strictly_forward_edges(
            "candidate_mask",
            edge.source_layer,
            &edge.consumer_layers,
            spec.num_layers,
        )?;
    }
    struct ExpectedMaskSpec {
        source: usize,
        consumers: Vec<usize>,
        top_k: Option<usize>,
        pos_inf: bool,
        secondary: bool,
    }
    let expected_masks = [
        ExpectedMaskSpec {
            source: 2,
            consumers: (3..=7).collect(),
            top_k: None,
            pos_inf: false,
            secondary: false,
        },
        ExpectedMaskSpec {
            source: 8,
            consumers: (9..=13).collect(),
            top_k: None,
            pos_inf: false,
            secondary: false,
        },
        ExpectedMaskSpec {
            source: 14,
            consumers: (15..=19).collect(),
            top_k: None,
            pos_inf: false,
            secondary: false,
        },
        ExpectedMaskSpec {
            source: 20,
            consumers: vec![21, 22, 23, 24, 28, 32, 36],
            top_k: Some(DS41_CANDIDATE_TOP_K),
            pos_inf: true,
            secondary: false,
        },
        ExpectedMaskSpec {
            source: 24,
            consumers: (25..=27).collect(),
            top_k: None,
            pos_inf: false,
            secondary: true,
        },
        ExpectedMaskSpec {
            source: 28,
            consumers: (29..=31).collect(),
            top_k: None,
            pos_inf: false,
            secondary: true,
        },
        ExpectedMaskSpec {
            source: 32,
            consumers: (33..=35).collect(),
            top_k: None,
            pos_inf: false,
            secondary: true,
        },
        ExpectedMaskSpec {
            source: 36,
            consumers: (37..=39).collect(),
            top_k: None,
            pos_inf: false,
            secondary: true,
        },
    ];
    for exp in &expected_masks {
        let Some(edge) = spec
            .candidate_mask_edges
            .iter()
            .find(|e| e.source_layer == exp.source)
        else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!(
                    "missing required CandidateMaskEdge from source L{}",
                    exp.source
                ),
            ));
        };
        let actual_set: BTreeSet<usize> = edge.consumer_layers.iter().copied().collect();
        let expected_set: BTreeSet<usize> = exp.consumers.iter().copied().collect();
        if actual_set != expected_set {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_topology",
                format!(
                    "CandidateMaskEdge L{} consumers mismatch: expected {:?}, got {:?}",
                    exp.source, exp.consumers, edge.consumer_layers
                ),
            ));
        }
        if edge.candidate_top_k != exp.top_k
            || edge.newest_visible_block_forced_pos_inf != exp.pos_inf
            || edge.is_secondary_refinement != exp.secondary
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "validate_ds41_topology",
                format!(
                    "CandidateMaskEdge L{} contract mismatch: top_k={:?} pos_inf={} secondary={}",
                    exp.source,
                    edge.candidate_top_k,
                    edge.newest_visible_block_forced_pos_inf,
                    edge.is_secondary_refinement
                ),
            ));
        }
    }

    // 5. Validate Hyper-Connection stream port and DSpark draft taps.
    if spec.hc_stream_port.streams != DS41_HC_STREAMS || !spec.hc_stream_port.staggered_pre_mix {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_ds41_topology",
            format!(
                "HcStreamPort requires streams={DS41_HC_STREAMS} and staggered_pre_mix=true, got streams={} staggered={}",
                spec.hc_stream_port.streams, spec.hc_stream_port.staggered_pre_mix
            ),
        ));
    }
    if spec.hc_stream_port.final_collapse != HcCollapseSite::L39FfnPre
        || spec.hc_stream_port.dspark_tap_layers != DS41_DSPARK_TAP_LAYERS
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "validate_ds41_topology",
            format!(
                "HcStreamPort requires final_collapse=L39FfnPre and dspark_tap_layers={:?}, got {:?}",
                DS41_DSPARK_TAP_LAYERS, spec.hc_stream_port.dspark_tap_layers
            ),
        ));
    }

    Ok(())
}

/// Checks whether a layer removal or replacement splice preserves DeepSeek-V4.1 cross-layer closure.
///
/// Rejects removal or unrebound replacement of ANY source layer (`L2, 8, 14, 20, 24, 28, 32, 36`)
/// — as well as unguarded removal of DSpark tap / HC final collapse layers (`L37, 38, 39`) — with
/// [`QuantErrorCode::ClosureIncomplete`] (exit 58).
///
/// Returns the sorted list of downstream consumer layers whose edges must be rebound when the edit
/// is explicitly authorized and rebound.
pub fn check_splice_layer_impact(
    spec: &Ds41TopologySpec,
    op: &Ds41SpliceOperation,
) -> CoreResult<Vec<usize>> {
    validate_ds41_topology(spec)?;

    let layer = match *op {
        Ds41SpliceOperation::RemoveLayer { layer }
        | Ds41SpliceOperation::ReplaceLayer { layer, .. } => layer,
    };
    if layer >= spec.num_layers {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "check_splice_layer_impact",
            format!("target layer L{layer} >= num_layers {}", spec.num_layers),
        ));
    }

    let dependents = spec.dependent_layers(layer);
    let is_source = spec.layers[layer].attention_class.is_source_layer() || !dependents.is_empty();
    let is_engram = spec.layers[layer].has_engram;
    let is_dspark_tap = spec.hc_stream_port.dspark_tap_layers.contains(&layer);
    let is_hc_collapse = layer == DS41_NUM_LAYERS - 1;

    match *op {
        Ds41SpliceOperation::RemoveLayer { .. } => {
            if is_source {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "check_splice_layer_impact",
                    format!(
                        "cannot remove DS4.1 source layer L{layer}: orphans cross-layer dependents {dependents:?}"
                    ),
                ));
            }
            if is_engram {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "check_splice_layer_impact",
                    format!(
                        "cannot remove DS4.1 Engram host layer L{layer}: breaks Engram conditional memory closure"
                    ),
                ));
            }
            if is_dspark_tap || is_hc_collapse {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "check_splice_layer_impact",
                    format!(
                        "cannot remove L{layer}: required by DSpark tap / HC final collapse closure"
                    ),
                ));
            }
            Ok(Vec::new())
        }
        Ds41SpliceOperation::ReplaceLayer {
            rebound_outgoing_edges,
            preserves_attention_class,
            ..
        } => {
            if is_source && (!rebound_outgoing_edges || !preserves_attention_class) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "check_splice_layer_impact",
                    format!(
                        "unrebound or class-breaking replacement of DS4.1 source layer L{layer} breaks closure for dependents {dependents:?}"
                    ),
                ));
            }
            if (is_dspark_tap || is_hc_collapse) && !rebound_outgoing_edges {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "check_splice_layer_impact",
                    format!(
                        "unrebound replacement of L{layer} breaks DSpark tap / HC collapse closure"
                    ),
                ));
            }
            Ok(dependents)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_q69_ir_pos() {
        let topo = Ds41TopologySpec::canonical_v41_flash();
        assert_eq!(topo.family, ComposeFamilyId::DeepSeekV41Flash);
        assert_eq!(topo.family.as_str(), "deepseek_v41_flash");
        assert_eq!(
            ComposeFamilyId::parse_label("deepseek_v41_flash"),
            ComposeFamilyId::DeepSeekV41Flash
        );
        assert_ne!(
            ComposeFamilyId::DeepSeekV41Flash,
            ComposeFamilyId::DeepSeekMla
        );
        validate_ds41_topology(&topo).unwrap();

        // Verify all 4 DS.3 attention classes + exact metadata properties.
        for l in [0, 1] {
            let cls = topo.layers[l].attention_class;
            assert_eq!(cls, Ds41AttentionClass::SwaOnlyL0L1);
            assert_eq!(cls.compress_ratio(), 0);
            assert_eq!(cls.rope_theta(), 10_000);
            assert!(!cls.yarn_enabled());
            assert!(!cls.has_wgate());
            assert!(!cls.has_full_indexer());
        }
        for l in [2, 8, 14] {
            let cls = topo.layers[l].attention_class;
            assert_eq!(cls, Ds41AttentionClass::CompressedRatio2WithWgate);
            assert_eq!(cls.compress_ratio(), 2);
            assert_eq!(cls.compressor_dtype(), Some(DType::FP32));
            assert!(cls.has_wgate());
            assert!(cls.has_full_indexer());
            assert!(cls.yarn_enabled());
            assert_eq!(cls.rope_theta(), 160_000);
        }
        let l20 = topo.layers[20].attention_class;
        assert_eq!(l20, Ds41AttentionClass::CompressedRatio1CandGenL20);
        assert_eq!(l20.compress_ratio(), 1);
        assert_eq!(l20.compressor_dtype(), Some(DType::BF16));
        assert!(!l20.has_wgate());
        assert!(l20.has_full_indexer());
        assert_eq!(l20.candidate_top_k(), Some(2048));
        assert!(l20.forces_newest_visible_block_pos_inf());

        for l in [24, 28, 32, 36] {
            let cls = topo.layers[l].attention_class;
            assert_eq!(cls, Ds41AttentionClass::SharedKeySecondaryIndex);
            assert_eq!(cls.compress_ratio(), 1);
            assert_eq!(cls.compressor_dtype(), None);
            assert!(!cls.has_wk_knorm());
            assert!(cls.is_source_layer());
        }

        // Verify exact HC stream port and RouteWeightSite.
        assert_eq!(topo.hc_stream_port.streams, 4);
        assert!(topo.hc_stream_port.staggered_pre_mix);
        assert_eq!(
            topo.hc_stream_port.final_collapse,
            HcCollapseSite::L39FfnPre
        );
        assert_eq!(topo.hc_stream_port.dspark_tap_layers, vec![37, 38, 39]);
        assert_eq!(topo.route_weight_site, RouteWeightSite::BeforeDownCast);

        // Non-source consumer layer removal succeeds with zero orphaned dependents.
        for consumer in [5, 11, 17, 22, 26, 30, 34] {
            let impacted = check_splice_layer_impact(
                &topo,
                &Ds41SpliceOperation::RemoveLayer { layer: consumer },
            )
            .unwrap();
            assert!(impacted.is_empty());
        }

        // Explicitly rebound class-preserving replacement of a source layer succeeds and reports dependents.
        let l20_deps = check_splice_layer_impact(
            &topo,
            &Ds41SpliceOperation::ReplaceLayer {
                layer: 20,
                rebound_outgoing_edges: true,
                preserves_attention_class: true,
            },
        )
        .unwrap();
        assert_eq!(l20_deps, (21..=39).collect::<Vec<_>>());
    }

    #[test]
    fn t_q69_ir_neg() {
        let topo = Ds41TopologySpec::canonical_v41_flash();

        // Removing OR unrebound-replacing ANY of the 8 source layers MUST fail with ClosureIncomplete (exit 58)!
        for src in DS41_SOURCE_LAYERS {
            let rm_err =
                check_splice_layer_impact(&topo, &Ds41SpliceOperation::RemoveLayer { layer: src })
                    .unwrap_err();
            assert_eq!(
                rm_err.quant_code(),
                Some(QuantErrorCode::ClosureIncomplete),
                "removing source L{src} must fail with ClosureIncomplete"
            );
            assert_eq!(rm_err.cli_exit_code(), 58);

            let repl_err = check_splice_layer_impact(
                &topo,
                &Ds41SpliceOperation::ReplaceLayer {
                    layer: src,
                    rebound_outgoing_edges: false,
                    preserves_attention_class: true,
                },
            )
            .unwrap_err();
            assert_eq!(
                repl_err.quant_code(),
                Some(QuantErrorCode::ClosureIncomplete),
                "unrebound replace of source L{src} must fail with ClosureIncomplete"
            );
            assert_eq!(repl_err.cli_exit_code(), 58);

            let cls_err = check_splice_layer_impact(
                &topo,
                &Ds41SpliceOperation::ReplaceLayer {
                    layer: src,
                    rebound_outgoing_edges: true,
                    preserves_attention_class: false,
                },
            )
            .unwrap_err();
            assert_eq!(
                cls_err.quant_code(),
                Some(QuantErrorCode::ClosureIncomplete),
                "class-breaking replace of source L{src} must fail with ClosureIncomplete"
            );
            assert_eq!(cls_err.cli_exit_code(), 58);
        }

        // Removing DSpark tap / HC collapse layer L39 also fails closed with ClosureIncomplete.
        let l39_err =
            check_splice_layer_impact(&topo, &Ds41SpliceOperation::RemoveLayer { layer: 39 })
                .unwrap_err();
        assert_eq!(
            l39_err.quant_code(),
            Some(QuantErrorCode::ClosureIncomplete)
        );
        assert_eq!(l39_err.cli_exit_code(), 58);

        // Wrong family (DeepSeekMla instead of DeepSeekV41Flash) fails closed.
        let mut wrong_fam = topo.clone();
        wrong_fam.family = ComposeFamilyId::DeepSeekMla;
        assert_eq!(
            validate_ds41_topology(&wrong_fam).unwrap_err().quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // Dropping L20->secondary IndexerKeyEdge fails with ClosureIncomplete (exit 58).
        let mut missing_idx = topo.clone();
        missing_idx.indexer_key_edges.clear();
        let idx_err = validate_ds41_topology(&missing_idx).unwrap_err();
        assert_eq!(
            idx_err.quant_code(),
            Some(QuantErrorCode::ClosureIncomplete)
        );
        assert_eq!(idx_err.cli_exit_code(), 58);

        // Dropping L20 newest-visible-block +inf forcing fails closed.
        let mut bad_l20_cand = topo.clone();
        if let Some(edge) = bad_l20_cand
            .candidate_mask_edges
            .iter_mut()
            .find(|e| e.source_layer == 20)
        {
            edge.newest_visible_block_forced_pos_inf = false;
        }
        assert_eq!(
            validate_ds41_topology(&bad_l20_cand)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // Illegal RouteWeightSite::AfterDownProj fails closed.
        let mut bad_route_site = topo;
        bad_route_site.route_weight_site = RouteWeightSite::AfterDownProj;
        assert_eq!(
            validate_ds41_topology(&bad_route_site)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
    }
}
