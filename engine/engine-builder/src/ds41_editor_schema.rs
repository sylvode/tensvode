//! Schema types, `Ds41Inventory` (`96,085`-key breakdown), and strict `tv-ds-edit/v1` JSON
//! patch definitions for [`crate::ds41_editor`] (`Q67`, `Q73`, `DS.4`).

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L1_ROWS, DS41_ENGRAM_L14_MULTS, DS41_ENGRAM_L14_ROWS,
    DS41_SWIGLU_LIMIT, ds41_engram_primes,
};
use tensvode_quant_pack::Digest;

/// Canonical DeepSeek-V4.1-Flash-1214 schema key total (`96,085`).
pub const DS41_TOTAL_SCHEMA_KEYS: usize = 96_085;
/// Canonical DeepSeek-V4.1 routed projection count (`40 * 384 * 3 = 46,080`).
pub const DS41_ROUTED_PROJECTION_COUNT: usize = 46_080;
/// Canonical DeepSeek-V4.1 backbone layer count (`40`).
pub const DS41_BACKBONE_LAYERS: usize = 40;
/// Canonical DeepSeek-V4.1 backbone routed experts per layer (`384`).
pub const DS41_BACKBONE_EXPERTS: usize = 384;
/// Canonical DeepSeek-V4.1 backbone `top_k` minimum surviving experts (`6`).
pub const DS41_BACKBONE_MIN_SURVIVING: usize = 6;
/// Canonical DeepSeek-V4.1 MTP `top_k` minimum surviving experts (`3`).
pub const DS41_MTP_MIN_SURVIVING: usize = 3;
/// Canonical DeepSeek-V4.1 total routed scalar weights (`40 * 384 * 3 * 5120 * 2304`).
pub const DS41_TOTAL_ROUTED_SCALARS: u64 = 543_581_798_400;
/// Canonical DeepSeek-V4.1 expert hidden & intermediate dims (`[I=2304, H=5120]`).
pub const DS41_EXPERT_INTERMEDIATE_DIM: usize = 2304;
pub const DS41_EXPERT_HIDDEN_DIM: usize = 5120;

/// Exact component inventory accounting for the `96,085`-key DeepSeek-V4.1-Flash-1214 schema (`DS.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ds41Inventory {
    pub backbone_layers: usize,
    pub routed_experts_per_layer: usize,
    pub routed_projections: usize,
    pub routed_weight_and_scale_keys: usize,
    pub shared_experts: usize,
    pub shared_expert_keys: usize,
    pub router_keys: usize,
    pub hc_keys: usize,
    pub attention_classes: usize,
    pub attention_keys: usize,
    /// Resident dense Engram projections (`L1/L14` `q`, `k`, `wkv`) strictly separated from SSD tables.
    pub engram_resident_keys: usize,
    /// SSD-paged Engram table keys (`L1` + `L14` weight+scale tables).
    pub engram_ssd_table_keys: usize,
    pub engram_l1_rows: u64,
    pub engram_l14_rows: u64,
    pub mtp_layers: usize,
    pub mtp_keys: usize,
    pub vit_layers: usize,
    pub vision_and_aligner_keys: usize,
    pub global_backbone_keys: usize,
    pub routed_scalars: u64,
}

impl Ds41Inventory {
    /// Returns the authoritative DeepSeek-V4.1-Flash-1214 schema inventory summing to `96,085` keys.
    #[must_use]
    pub const fn canonical_1214() -> Self {
        Self {
            backbone_layers: DS41_BACKBONE_LAYERS,
            routed_experts_per_layer: DS41_BACKBONE_EXPERTS,
            routed_projections: DS41_ROUTED_PROJECTION_COUNT,
            routed_weight_and_scale_keys: DS41_ROUTED_PROJECTION_COUNT * 2, // 92,160
            shared_experts: DS41_BACKBONE_LAYERS,                           // 40
            shared_expert_keys: DS41_BACKBONE_LAYERS * 3 * 2,               // 240
            router_keys: DS41_BACKBONE_LAYERS * 3,                          // 120
            hc_keys: DS41_BACKBONE_LAYERS * 6,                              // 240
            attention_classes: 4,
            attention_keys: 460,
            engram_resident_keys: 8,
            engram_ssd_table_keys: 4,
            engram_l1_rows: DS41_ENGRAM_L1_ROWS,
            engram_l14_rows: DS41_ENGRAM_L14_ROWS,
            mtp_layers: 3,
            mtp_keys: 2_374,
            vit_layers: 32,
            vision_and_aligner_keys: 459,
            global_backbone_keys: 20,
            routed_scalars: DS41_TOTAL_ROUTED_SCALARS,
        }
    }

    /// Exact sum of all schema keys across routed, shared, attention, dual Engram, MTP, ViT+Aligner,
    /// and global backbone tensors (`96,085`).
    #[must_use]
    pub const fn total_schema_keys(&self) -> usize {
        self.routed_weight_and_scale_keys
            + self.shared_expert_keys
            + self.router_keys
            + self.hc_keys
            + self.attention_keys
            + self.engram_resident_keys
            + self.engram_ssd_table_keys
            + self.mtp_keys
            + self.vision_and_aligner_keys
            + self.global_backbone_keys
    }

    /// Total SSD Engram table rows across Layer 1 and Layer 14 (`768,022,850`).
    #[must_use]
    pub const fn total_engram_ssd_rows(&self) -> u64 {
        self.engram_l1_rows + self.engram_l14_rows
    }
}

/// Computes canonical SHA-256 digests of the frozen DS V4.1 Engram primes and multipliers for `layer`
/// (`layer == 1` or `layer == 14`).
pub fn canonical_engram_digests(layer: usize) -> CoreResult<(String, String)> {
    let primes = ds41_engram_primes();
    let (p_slice, m_slice) = match layer {
        1 => (&primes[0], &DS41_ENGRAM_L1_MULTS),
        14 => (&primes[1], &DS41_ENGRAM_L14_MULTS),
        _ => {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "canonical_engram_digests",
                format!("layer {layer} is not an Engram layer (expected 1 or 14)"),
            ));
        }
    };
    let mut p_bytes = Vec::with_capacity(p_slice.len() * 8);
    for &p in p_slice {
        p_bytes.extend_from_slice(&p.to_le_bytes());
    }
    let mut m_bytes = Vec::with_capacity(m_slice.len() * 8);
    for &m in m_slice {
        m_bytes.extend_from_slice(&m.to_le_bytes());
    }
    Ok((
        Digest::hash_raw(&p_bytes).to_hex(),
        Digest::hash_raw(&m_bytes).to_hex(),
    ))
}

/// Projection role inside a 3-projection MoE expert (`gate` | `up` | `down`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EditProjectionRole {
    Gate,
    Up,
    Down,
}

/// Router row update policy for `replace_expert` / `replace_projection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterPolicy {
    KeepTarget,
    CopyDonorRowAndBias,
}

/// Splice action kind for `splice_layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpliceAction {
    Insert,
    Remove,
    Replace,
    Move,
}

/// Cross-layer edge kind for `splice_layer.rebind_consumers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditEdgeKind {
    CompressedKv,
    IndexerKey,
    CandidateMask,
}

/// Explicit consumer edge rebinding supplied with `splice_layer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RebindConsumerSpec {
    pub edge_kind: EditEdgeKind,
    pub consumer_layer: usize,
    pub new_source_layer: usize,
}

/// Target memory group for `set_residency`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResidencyTarget {
    Engram,
    Routed,
    Kv,
    Fixed,
}

/// Residency placement tier for `set_residency`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTier {
    Resident,
    Ssd,
    SsdPaged,
    SsdExpertStream,
    HostPinned,
}

/// Structural safety invariants required on a `tv-ds-edit/v1` patch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditRequirements {
    pub top_k: usize,
    pub shared: usize,
    pub allow_dangling_edges: bool,
    #[serde(default)]
    pub mtp_top_k: Option<usize>,
    #[serde(default)]
    pub preserve_shared_experts: Option<bool>,
}

/// All 15 DS.4 transactional component edit operations matching `tv-ds-edit.v1.schema.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Ds41EditOp {
    ReorderStorage {
        layer: usize,
        #[serde(default)]
        swap_origin_ids: Option<[u32; 2]>,
        #[serde(default)]
        physical_order: Option<Vec<u32>>,
    },
    Relocate {
        layer: usize,
        origin_ids: Vec<u32>,
        target_shard: String,
        #[serde(default)]
        alignment: Option<u64>,
    },
    Extract {
        layer: usize,
        origin_id: u32,
        out: String,
        #[serde(default)]
        projections: Option<Vec<EditProjectionRole>>,
        #[serde(default)]
        include_router_row: Option<bool>,
    },
    ReplaceExpert {
        layer: usize,
        origin_id: u32,
        donor: String,
        router_policy: RouterPolicy,
        projections: Vec<EditProjectionRole>,
    },
    ReplaceProjection {
        layer: usize,
        origin_id: u32,
        projection: EditProjectionRole,
        donor: String,
        coordinate_frame_verified: bool,
        #[serde(default)]
        router_policy: Option<RouterPolicy>,
    },
    Mask {
        layer: usize,
        origin_ids: Vec<u32>,
    },
    Prune {
        layer: usize,
        origin_ids: Vec<u32>,
        #[serde(default)]
        save_inverse_payload: Option<bool>,
    },
    Restore {
        layer: usize,
        origin_ids: Vec<u32>,
        #[serde(default)]
        from_revision: Option<u64>,
    },
    SliceChannels {
        layer: usize,
        origin_id: u32,
        kept_channels: Vec<usize>,
        projections: Vec<EditProjectionRole>,
        /// Optional per-projection sequences for explicit desync detection in programmatic callers.
        #[serde(default)]
        kept_gate: Option<Vec<usize>>,
        #[serde(default)]
        kept_up: Option<Vec<usize>>,
        #[serde(default)]
        kept_down: Option<Vec<usize>>,
        #[serde(default)]
        allow_requantize: Option<bool>,
        #[serde(default)]
        save_inverse_payload: Option<bool>,
    },
    MergeAdapter {
        layer: usize,
        #[serde(default)]
        origin_id: Option<u32>,
        #[serde(default)]
        target_role: Option<String>,
        adapter_ref: String,
        rank: usize,
        alpha: f64,
        #[serde(default)]
        allow_requantize: Option<bool>,
        #[serde(default)]
        preserve_business_lora_ledger: Option<bool>,
    },
    SpliceLayer {
        action: SpliceAction,
        layer: usize,
        #[serde(default)]
        target_layer: Option<usize>,
        #[serde(default)]
        donor_layer: Option<String>,
        #[serde(default)]
        rebind_consumers: Vec<RebindConsumerSpec>,
    },
    BindTable {
        layer: usize,
        table_ref: String,
        primes_sha256: String,
        multipliers_sha256: String,
        #[serde(default)]
        token_map_sha256: Option<String>,
        #[serde(default)]
        page_bytes: Option<u64>,
    },
    AttachDraft {
        draft_ref: String,
        target_layers: Vec<usize>,
        #[serde(default)]
        block_size: Option<usize>,
        #[serde(default)]
        noise_token_id: Option<u32>,
    },
    SetVariant {
        #[serde(default)]
        layer: Option<usize>,
        #[serde(default)]
        origin_id: Option<u32>,
        #[serde(default)]
        projections: Option<Vec<EditProjectionRole>>,
        format_key: String,
        #[serde(default)]
        variant_id: Option<String>,
        #[serde(default)]
        allow_requantize: Option<bool>,
    },
    SetResidency {
        target: ResidencyTarget,
        #[serde(default)]
        layer: Option<usize>,
        #[serde(default)]
        origin_ids: Option<Vec<u32>>,
        residency: ResidencyTier,
        #[serde(default)]
        engram_page_bytes: Option<u64>,
        #[serde(default)]
        pool_slots: Option<usize>,
    },
}

/// Complete replayable `tv-ds-edit/v1` patch document matching `tv-ds-edit.v1.schema.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ds41EditPatch {
    pub schema: String,
    pub base_lock: String,
    pub expected_revision: u64,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub allow_requantize: bool,
    pub operations: Vec<Ds41EditOp>,
    pub require: EditRequirements,
}

impl Ds41EditPatch {
    /// Parses a strict `tv-ds-edit/v1` JSON patch (rejects wrong schema, empty operations, or
    /// unsafe host paths).
    pub fn from_json_str(json: &str) -> CoreResult<Self> {
        let patch: Self = serde_json::from_str(json).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41EditPatch::from_json_str",
                format!("invalid tv-ds-edit/v1 JSON: {e}"),
            )
        })?;
        patch.validate_syntax()?;
        Ok(patch)
    }

    pub fn validate_syntax(&self) -> CoreResult<()> {
        if self.schema != "tv-ds-edit/v1" {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Ds41EditPatch::validate_syntax",
                format!("unsupported edit patch schema `{}`", self.schema),
            ));
        }
        if self.operations.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41EditPatch::validate_syntax",
                "edit patch must contain at least one operation",
            ));
        }
        validate_safe_rel_ref(&self.base_lock, "base_lock")?;
        Ok(())
    }
}

/// Donor expert payload registered into the workspace donor registry for `replace_expert` /
/// `replace_projection` validation (checking `[I, H]`, `swiglu_limit`, and projection payloads).
#[derive(Clone, Debug, PartialEq)]
pub struct DonorExpertPayload {
    pub donor_ref: String,
    pub intermediate_dim: usize,
    pub hidden_dim: usize,
    pub swiglu_limit: f32,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub router_row: Vec<f32>,
    pub router_bias: f32,
    pub router_bias_vl: f32,
}

impl DonorExpertPayload {
    /// Constructs a donor matching canonical DS V4.1 `swiglu_limit = 10.0`.
    #[must_use]
    pub fn new(
        donor_ref: impl Into<String>,
        intermediate_dim: usize,
        hidden_dim: usize,
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
    ) -> Self {
        Self {
            donor_ref: donor_ref.into(),
            intermediate_dim,
            hidden_dim,
            swiglu_limit: DS41_SWIGLU_LIMIT,
            gate,
            up,
            down,
            router_row: vec![0.0_f32; hidden_dim.min(16)],
            router_bias: 0.0,
            router_bias_vl: 0.0,
        }
    }
}

pub(crate) fn validate_safe_rel_ref(path: &str, field: &'static str) -> CoreResult<()> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains('~')
        || path.contains("..")
        || path.contains("//")
        || path.ends_with('/')
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            field,
            format!("unsafe or host-path reference `{path}` rejected in `{field}`"),
        ));
    }
    Ok(())
}
