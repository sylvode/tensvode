//! DeepSeek-V4.1 transactional workspace commands for `tv quant`:
//! `decompose`, `inventory`, `extract`, `edit`, and `compose` (`Q67`, `Q73`, `Q78`, `DS.4`, `DS.8`).
//!
//! Persists replayable `tv-ds-workspace/v1` state on disk and replays every committed
//! `tv-ds-edit/v1` patch through [`Ds41EditWorkspace`] to guarantee exact CAS `--expect-revision`,
//! zero-side-effect `--dry-run`, logical `origin_id` addressing, and bit-exact `--undo`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::{
    DonorExpertPayload, Ds41EditOp, Ds41EditPatch, Ds41EditWorkspace, Ds41Inventory,
    EditTransactionPhase, SupportedModelFamily, auto_adapt_model_path,
};
use tensvode_engine_sdk::canonical_cli_parity_digest;
use tensvode_quant_pack::{
    Digest, ENGRAM_ROW_BYTES, ENGRAM_SCALE_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES,
    validate_safe_rel_path,
};

use crate::component_safety::{OutputAliasGuard, write_bytes_synced};
use crate::quant_cli::{
    LogicalDiffSummary, QuantCliFlags, TV_QUANT_BASELINE_CONTEXT_1M, TV_QUANT_CLI_SCHEMA_V1,
    canonical_json_string, flag_val, has_flag, parse_u64_flag, parse_usize_flag, reject_remote_uri,
    write_out_if_not_dry_run,
};

pub(crate) const WORKSPACE_SCHEMA_V1: &str = "tv-ds-workspace/v1";
pub(crate) const WORKSPACE_FILE_NAME: &str = "workspace.json";
pub(crate) const SOURCE_LOCK_FILE_NAME: &str = "source.lock.json";
pub(crate) const COMPOSED_SPEC_FILE_NAME: &str = "composed.spec.json";
pub(crate) const COMPOSED_SPEC_SCHEMA_V1: &str = "tv-ds-composed/v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PersistedDonorRecord {
    pub(crate) donor_ref: String,
    pub(crate) layer: Option<usize>,
    pub(crate) origin_id: Option<u32>,
    pub(crate) intermediate_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) swiglu_limit: f32,
    pub(crate) gate_hex: String,
    pub(crate) up_hex: String,
    pub(crate) down_hex: String,
    pub(crate) router_row: Vec<f32>,
    pub(crate) router_bias: f32,
    pub(crate) logical_content_digest: Digest,
}

impl PersistedDonorRecord {
    fn to_donor_payload(&self) -> CoreResult<DonorExpertPayload> {
        let mut donor = DonorExpertPayload::new(
            self.donor_ref.clone(),
            self.intermediate_dim,
            self.hidden_dim,
            decode_hex_bytes(&self.gate_hex)?,
            decode_hex_bytes(&self.up_hex)?,
            decode_hex_bytes(&self.down_hex)?,
        );
        donor.swiglu_limit = self.swiglu_limit;
        donor.router_row = self.router_row.clone();
        donor.router_bias = self.router_bias;
        Ok(donor)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PersistedEngramSpec {
    pub(crate) layer_id: u32,
    pub(crate) row_count: u64,
    pub(crate) page_bytes: u64,
    pub(crate) weight_rel_path: String,
    pub(crate) scale_rel_path: String,
    pub(crate) weight_sha256: Digest,
    pub(crate) scale_sha256: Digest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PersistedDs41Workspace {
    pub(crate) schema: String,
    pub(crate) family: String,
    pub(crate) source_model_rev: String,
    pub(crate) source_digest: Digest,
    pub(crate) num_backbone_layers: usize,
    pub(crate) origin_ids_per_layer: Vec<u32>,
    pub(crate) intermediate_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) group_size: usize,
    pub(crate) revision: u64,
    pub(crate) base_digest: Digest,
    pub(crate) current_digest: Digest,
    pub(crate) engram_tables: Vec<PersistedEngramSpec>,
    pub(crate) committed_patches: Vec<Ds41EditPatch>,
    pub(crate) registered_donors: BTreeMap<String, PersistedDonorRecord>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ComposedExpertEntry {
    pub(crate) origin_id: u32,
    pub(crate) alive: bool,
    pub(crate) pruned: bool,
    pub(crate) format_key: String,
    pub(crate) alignment_bytes: u64,
    pub(crate) gate_hex: String,
    pub(crate) up_hex: String,
    pub(crate) down_hex: String,
    pub(crate) router_row: Vec<f32>,
    pub(crate) router_bias: f32,
    pub(crate) logical_content_digest: Digest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ComposedLayerEntry {
    pub(crate) layer_id: usize,
    pub(crate) shared_expert_present: bool,
    pub(crate) physical_order: Vec<u32>,
    pub(crate) experts: Vec<ComposedExpertEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ComposedQuantSpec {
    pub(crate) schema: String,
    pub(crate) model_family: String,
    pub(crate) source_model_rev: String,
    pub(crate) revision: u64,
    pub(crate) workspace_sha256: Digest,
    pub(crate) graph_ref: Digest,
    pub(crate) binding_id: Digest,
    pub(crate) layers: Vec<ComposedLayerEntry>,
    pub(crate) engram_tables: Vec<PersistedEngramSpec>,
    pub(crate) context_baseline_tokens: u64,
    pub(crate) canonical_digest: Digest,
}

pub(crate) fn encode_hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

pub(crate) fn decode_hex_bytes(hex: &str) -> CoreResult<Vec<u8>> {
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_ds41::decode_hex_bytes",
            "hex byte payload must have even length",
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> CoreResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_ds41::hex_nibble",
            format!("invalid hex byte 0x{b:02x}"),
        )),
    }
}

pub(crate) fn load_persisted_workspace(ws_dir: &Path) -> CoreResult<PersistedDs41Workspace> {
    let path = ws_dir.join(WORKSPACE_FILE_NAME);
    let raw = fs::read_to_string(&path).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant_cli_ds41::load_persisted_workspace",
            format!("failed reading workspace.json: {err}"),
        )
    })?;
    let ws: PersistedDs41Workspace = serde_json::from_str(&raw).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_ds41::load_persisted_workspace",
            format!("invalid workspace.json: {err}"),
        )
    })?;
    if ws.schema != WORKSPACE_SCHEMA_V1 {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "quant_cli_ds41::load_persisted_workspace",
            format!("unsupported workspace schema `{}`", ws.schema),
        ));
    }
    Ok(ws)
}

/// Replays persisted patches up to `target_revision` through the live [`Ds41EditWorkspace`] engine.
pub(crate) fn replay_workspace_at_revision(
    ws_dir: &Path,
    persisted: &PersistedDs41Workspace,
    target_revision: Option<u64>,
) -> CoreResult<Ds41EditWorkspace> {
    let max_rev = persisted.committed_patches.len() as u64;
    let rev = target_revision.unwrap_or(persisted.revision);
    if rev > max_rev || rev > persisted.revision {
        return Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_cli_ds41::replay_workspace_at_revision",
            format!(
                "requested revision {rev} exceeds workspace revision {}",
                persisted.revision
            ),
        ));
    }

    let mut live = Ds41EditWorkspace::new_ds41_fixture(
        persisted.num_backbone_layers,
        &persisted.origin_ids_per_layer,
        persisted.intermediate_dim,
        persisted.hidden_dim,
        persisted.group_size,
    );
    for donor in persisted.registered_donors.values() {
        live.register_donor(donor.to_donor_payload()?);
    }
    for patch in persisted.committed_patches.iter().take(rev as usize) {
        register_referenced_donors_from_disk(ws_dir, patch, &mut live)?;
        let expected = patch.expected_revision;
        let draft = live.stage_draft(patch.clone())?;
        let checked = live.check_draft(&draft)?;
        let _ = live.commit_checked(checked, expected)?;
    }
    Ok(live)
}

fn register_referenced_donors_from_disk(
    ws_dir: &Path,
    patch: &Ds41EditPatch,
    live: &mut Ds41EditWorkspace,
) -> CoreResult<()> {
    for op in &patch.operations {
        let donor_ref = match op {
            Ds41EditOp::ReplaceExpert { donor, .. }
            | Ds41EditOp::ReplaceProjection { donor, .. } => Some(donor.as_str()),
            _ => None,
        };
        if let Some(rel) = donor_ref {
            validate_safe_rel_path(rel)?;
            let candidate = ws_dir.join(rel);
            if candidate.is_file() {
                let raw = fs::read_to_string(&candidate).map_err(|err| {
                    CoreError::IoError(format!("failed reading donor `{rel}`: {err}"))
                })?;
                let mut rec: PersistedDonorRecord = serde_json::from_str(&raw).map_err(|err| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "quant_cli_ds41::register_referenced_donors",
                        format!("invalid donor JSON `{rel}`: {err}"),
                    )
                })?;
                rec.donor_ref = rel.to_string();
                live.register_donor(rec.to_donor_payload()?);
            }
        }
    }
    Ok(())
}

pub(crate) fn run_decompose(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let source = flag_val(args, "--source").ok_or(CoreError::Config(
        "tv quant decompose requires --source <path>",
    ))?;
    let out = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv quant decompose requires --out <workspace-dir>",
    ))?;
    reject_remote_uri(source, flags.offline, "tv quant decompose")?;
    reject_remote_uri(out, flags.offline, "tv quant decompose --out")?;

    let src_path = Path::new(source);
    let out_path = Path::new(out);
    if !src_path.exists() {
        return Err(CoreError::IoError(format!(
            "source snapshot does not exist: {}",
            src_path.display()
        )));
    }

    let requested_family = flag_val(args, "--family");
    let detected = detect_snapshot_family_and_geometry(src_path, requested_family)?;

    let live = Ds41EditWorkspace::new_ds41_fixture(
        detected.num_backbone_layers,
        &detected.origin_ids,
        detected.intermediate_dim,
        detected.hidden_dim,
        detected.group_size,
    );
    let base_digest = live.workspace_sha256();

    // Generate deterministic Engram tables for L1 & L14 (16 rows each for compact offline snapshots).
    let engram_specs = build_engram_specs(detected.source_digest, detected.engram_page_bytes);

    let persisted = PersistedDs41Workspace {
        schema: WORKSPACE_SCHEMA_V1.to_string(),
        family: detected.family.clone(),
        source_model_rev: detected.source_model_rev.clone(),
        source_digest: detected.source_digest,
        num_backbone_layers: detected.num_backbone_layers,
        origin_ids_per_layer: detected.origin_ids.clone(),
        intermediate_dim: detected.intermediate_dim,
        hidden_dim: detected.hidden_dim,
        group_size: detected.group_size,
        revision: 0,
        base_digest,
        current_digest: base_digest,
        engram_tables: engram_specs.iter().map(|(s, _, _)| s.clone()).collect(),
        committed_patches: Vec::new(),
        registered_donors: BTreeMap::new(),
    };

    if !flags.dry_run {
        guard_non_overlapping_dir(out_path, &[src_path])?;
        fs::create_dir_all(out_path.join("engram"))
            .map_err(|err| CoreError::IoError(format!("mkdir engram: {err}")))?;
        fs::create_dir_all(out_path.join("donors"))
            .map_err(|err| CoreError::IoError(format!("mkdir donors: {err}")))?;

        for (spec, weights, scales) in &engram_specs {
            write_bytes_synced(&out_path.join(&spec.weight_rel_path), weights)?;
            write_bytes_synced(&out_path.join(&spec.scale_rel_path), scales)?;
        }

        let lock_doc = serde_json::json!({
            "schema": "tv-source-lock/v1",
            "family": persisted.family,
            "source_model_rev": persisted.source_model_rev,
            "source_digest": persisted.source_digest,
            "base_digest": persisted.base_digest,
        });
        let lock_json = canonical_json_string(&lock_doc)?;
        write_bytes_synced(&out_path.join(SOURCE_LOCK_FILE_NAME), lock_json.as_bytes())?;

        let ws_json = canonical_json_string(&persisted)?;
        write_bytes_synced(&out_path.join(WORKSPACE_FILE_NAME), ws_json.as_bytes())?;
    }

    let canonical_digest = canonical_cli_parity_digest(
        "quant_decompose",
        &[
            ("base_digest", &base_digest.to_hex()),
            ("family", &persisted.family),
            ("layers", &persisted.num_backbone_layers.to_string()),
            ("source_digest", &persisted.source_digest.to_hex()),
        ],
    );
    let summary = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "decompose",
        "family": persisted.family,
        "source_model_rev": persisted.source_model_rev,
        "source_digest": persisted.source_digest,
        "base_digest": base_digest,
        "revision": 0,
        "num_backbone_layers": persisted.num_backbone_layers,
        "origin_ids_per_layer": persisted.origin_ids_per_layer,
        "engram_layer_count": persisted.engram_tables.len(),
        "dry_run": flags.dry_run,
        "persisted": !flags.dry_run,
        "status": if flags.dry_run { "DRY_RUN_ONLY" } else { "DECOMPOSED" },
        "canonical_digest": canonical_digest,
    });
    canonical_json_string(&summary)
}

struct SnapshotGeometry {
    family: String,
    source_model_rev: String,
    source_digest: Digest,
    num_backbone_layers: usize,
    origin_ids: Vec<u32>,
    intermediate_dim: usize,
    hidden_dim: usize,
    group_size: usize,
    engram_page_bytes: u64,
}

fn detect_snapshot_family_and_geometry(
    src_path: &Path,
    requested_family: Option<&str>,
) -> CoreResult<SnapshotGeometry> {
    let mut num_layers = 20_usize;
    let mut origin_ids = vec![0_u32, 1, 2, 3, 4, 5, 7, 91];
    let mut intermediate_dim = 64_usize;
    let mut hidden_dim = 32_usize;
    let mut group_size = 32_usize;
    let mut source_model_rev = "ds41-flash-1214".to_string();
    let mut detected_family = SupportedModelFamily::DeepSeekV41Flash;
    let mut digest_material = Vec::new();

    if src_path.is_dir() && src_path.join("config.json").is_file() {
        let cfg_raw = fs::read_to_string(src_path.join("config.json"))
            .map_err(|err| CoreError::IoError(format!("read config.json: {err}")))?;
        digest_material.extend_from_slice(cfg_raw.as_bytes());
        let doc = parse_json_doc(&cfg_raw)?;
        if let Some(mt) = doc.get("model_type").and_then(DocValue::as_str) {
            source_model_rev = mt.to_string();
        }
        if let Some(n) = doc.get("num_hidden_layers").and_then(DocValue::as_usize) {
            num_layers = n.clamp(1, 64);
        }
        if let Some(h) = doc.get("hidden_size").and_then(DocValue::as_usize) {
            hidden_dim = h.clamp(16, 5120);
        }
        if let Some(inter) = doc
            .get("moe_intermediate_size")
            .or_else(|| doc.get("intermediate_size"))
            .and_then(DocValue::as_usize)
        {
            intermediate_dim = inter.clamp(16, 2304);
        }
        if let Some(g) = doc.get("quant_group_size").and_then(DocValue::as_usize) {
            group_size = g.max(1);
        }
        if let Some(arr) = doc.get("ds41_origin_ids").and_then(DocValue::as_array) {
            let parsed: Vec<u32> = arr
                .iter()
                .filter_map(DocValue::as_usize)
                .filter_map(|v| u32::try_from(v).ok())
                .collect();
            if parsed.len() >= 6 {
                origin_ids = parsed;
            }
        }
        if let Ok(adapt) = auto_adapt_model_path(src_path)
            && adapt.family != SupportedModelFamily::Unknown
        {
            detected_family = adapt.family;
        }
        // Hash sorted shard bytes inside source directory for deterministic source_digest.
        if let Ok(entries) = fs::read_dir(src_path) {
            let mut names: Vec<String> = entries
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    p.is_file()
                        .then(|| e.file_name().to_string_lossy().into_owned())
                })
                .collect();
            names.sort();
            for name in names {
                if name == "config.json" {
                    continue;
                }
                if let Ok(b) = fs::read(src_path.join(&name)) {
                    digest_material.extend_from_slice(name.as_bytes());
                    digest_material.extend_from_slice(Digest::hash_raw(&b).as_bytes());
                }
            }
        }
    } else if let Ok(adapt) = auto_adapt_model_path(src_path) {
        if adapt.family != SupportedModelFamily::Unknown {
            detected_family = adapt.family;
        }
        digest_material.extend_from_slice(adapt.to_canonical_json().as_bytes());
    } else if src_path.is_file() {
        let bytes = fs::read(src_path)
            .map_err(|err| CoreError::IoError(format!("read source file: {err}")))?;
        digest_material.extend_from_slice(Digest::hash_raw(&bytes).as_bytes());
    }

    let family_str = match requested_family {
        Some(req) => {
            let norm = req.trim().to_ascii_lowercase();
            let valid = SupportedModelFamily::all_supported()
                .iter()
                .any(|f| f.as_str() == norm)
                || norm == "deepseek-v4.1-flash-1214"
                || norm == "deepseek-v41-flash-1214";
            if !valid {
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "tv quant decompose --family",
                    format!("unknown model family `{req}`"),
                ));
            }
            if norm.contains("deepseek") && norm.contains("4") {
                "deepseek_v41_flash".to_string()
            } else {
                norm
            }
        }
        None => detected_family.as_str().to_string(),
    };

    let source_digest = Digest::hash_domain("ds41_source_snapshot", &digest_material);
    Ok(SnapshotGeometry {
        family: family_str,
        source_model_rev,
        source_digest,
        num_backbone_layers: num_layers,
        origin_ids,
        intermediate_dim,
        hidden_dim,
        group_size,
        engram_page_bytes: 16_384,
    })
}

fn build_engram_specs(
    source_digest: Digest,
    page_bytes: u64,
) -> Vec<(PersistedEngramSpec, Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    let row_count: u64 = 16;
    for layer_id in [1_u32, 14_u32] {
        let mut weights = vec![0_u8; (row_count * ENGRAM_WEIGHT_ROW_BYTES) as usize];
        let mut scales = vec![127_u8; (row_count * ENGRAM_SCALE_ROW_BYTES) as usize];
        let seed = source_digest.as_bytes();
        for (i, w) in weights.iter_mut().enumerate() {
            *w = seed[i % 32]
                .wrapping_add((layer_id as u8).wrapping_mul(17))
                .wrapping_add((i % 251) as u8);
        }
        for (i, s) in scales.iter_mut().enumerate() {
            *s = 120 + ((seed[i % 32] as usize + i + layer_id as usize) % 16) as u8;
        }
        let weight_sha256 = Digest::hash_raw(&weights);
        let scale_sha256 = Digest::hash_raw(&scales);
        let spec = PersistedEngramSpec {
            layer_id,
            row_count,
            page_bytes,
            weight_rel_path: format!("engram/layer_{layer_id}_weights.bin"),
            scale_rel_path: format!("engram/layer_{layer_id}_scales.bin"),
            weight_sha256,
            scale_sha256,
        };
        out.push((spec, weights, scales));
    }
    out
}

pub(crate) fn inspect_workspace_json(ws_dir: &Path) -> CoreResult<String> {
    let persisted = load_persisted_workspace(ws_dir)?;
    let live = replay_workspace_at_revision(ws_dir, &persisted, None)?;
    let canonical_digest = canonical_cli_parity_digest(
        "quant_inspect_workspace",
        &[
            ("family", &persisted.family),
            ("revision", &live.revision().to_string()),
            ("workspace_sha256", &live.workspace_sha256().to_hex()),
        ],
    );
    let doc = serde_json::json!({
        "schema": WORKSPACE_SCHEMA_V1,
        "format": "tv_ds_workspace",
        "model_family": persisted.family,
        "source_model_rev": persisted.source_model_rev,
        "source_digest": persisted.source_digest,
        "revision": live.revision(),
        "base_digest": persisted.base_digest,
        "workspace_sha256": live.workspace_sha256(),
        "num_backbone_layers": persisted.num_backbone_layers,
        "origin_ids_per_layer": persisted.origin_ids_per_layer,
        "engram_table_count": persisted.engram_tables.len(),
        "committed_patch_count": persisted.committed_patches.len(),
        "canonical_digest": canonical_digest,
    });
    canonical_json_string(&doc)
}

pub(crate) fn run_inventory(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let source = flag_val(args, "--source")
        .or_else(|| flag_val(args, "--workspace"))
        .ok_or(CoreError::Config(
            "tv quant inventory requires --source <path>",
        ))?;
    reject_remote_uri(source, flags.offline, "tv quant inventory")?;
    let out = flag_val(args, "--out");
    let src_path = Path::new(source);

    let inv = Ds41Inventory::canonical_1214();
    let (family, revision, workspace_sha256, observed_layers, observed_experts_per_layer) =
        if src_path.is_dir() && src_path.join(WORKSPACE_FILE_NAME).is_file() {
            let p = load_persisted_workspace(src_path)?;
            let live = replay_workspace_at_revision(src_path, &p, None)?;
            (
                p.family,
                live.revision(),
                live.workspace_sha256(),
                p.num_backbone_layers,
                p.origin_ids_per_layer.len(),
            )
        } else {
            let geom = detect_snapshot_family_and_geometry(src_path, None)?;
            (
                geom.family,
                0,
                geom.source_digest,
                geom.num_backbone_layers,
                geom.origin_ids.len(),
            )
        };

    let canonical_digest = canonical_cli_parity_digest(
        "quant_inventory",
        &[
            ("family", &family),
            ("revision", &revision.to_string()),
            ("total_schema_keys", &inv.total_schema_keys().to_string()),
            ("workspace_sha256", &workspace_sha256.to_hex()),
        ],
    );
    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "inventory",
        "family": family,
        "revision": revision,
        "workspace_sha256": workspace_sha256,
        "observed_layers": observed_layers,
        "observed_experts_per_layer": observed_experts_per_layer,
        "canonical_ds41_1214": {
            "total_schema_keys": inv.total_schema_keys(),
            "backbone_layers": inv.backbone_layers,
            "routed_experts_per_layer": inv.routed_experts_per_layer,
            "routed_projections": inv.routed_projections,
            "routed_weight_and_scale_keys": inv.routed_weight_and_scale_keys,
            "shared_experts": inv.shared_experts,
            "shared_expert_keys": inv.shared_expert_keys,
            "router_keys": inv.router_keys,
            "hc_keys": inv.hc_keys,
            "attention_classes": inv.attention_classes,
            "attention_keys": inv.attention_keys,
            "engram_resident_keys": inv.engram_resident_keys,
            "engram_ssd_table_keys": inv.engram_ssd_table_keys,
            "engram_l1_rows": inv.engram_l1_rows,
            "engram_l14_rows": inv.engram_l14_rows,
            "total_engram_ssd_rows": inv.total_engram_ssd_rows(),
            "engram_row_bytes": ENGRAM_ROW_BYTES,
            "mtp_layers": inv.mtp_layers,
            "mtp_keys": inv.mtp_keys,
            "vit_layers": inv.vit_layers,
            "vision_and_aligner_keys": inv.vision_and_aligner_keys,
            "global_backbone_keys": inv.global_backbone_keys,
            "routed_scalars": inv.routed_scalars,
        },
        "context_baseline_tokens": TV_QUANT_BASELINE_CONTEXT_1M,
        "dry_run": flags.dry_run,
        "canonical_digest": canonical_digest,
    });
    let json = canonical_json_string(&doc)?;
    write_out_if_not_dry_run(out, &[src_path], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_extract(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let ws = flag_val(args, "--workspace").ok_or(CoreError::Config(
        "tv quant extract requires --workspace <dir>",
    ))?;
    let layer = parse_usize_flag(args, "--layer")?
        .ok_or(CoreError::Config("tv quant extract requires --layer <idx>"))?;
    let expert_u64 = parse_u64_flag(args, "--expert")?.ok_or(CoreError::Config(
        "tv quant extract requires --expert <origin_id>",
    ))?;
    let expert_id = u32::try_from(expert_u64).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv quant extract",
            "expert origin_id exceeds u32",
        )
    })?;
    let out = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv quant extract requires --out <donor-file>",
    ))?;
    let rev = parse_u64_flag(args, "--revision")?;

    reject_remote_uri(ws, flags.offline, "tv quant extract")?;
    reject_remote_uri(out, flags.offline, "tv quant extract --out")?;

    let ws_dir = Path::new(ws);
    let persisted = load_persisted_workspace(ws_dir)?;
    let live = replay_workspace_at_revision(ws_dir, &persisted, rev)?;
    let exp = live.expert(layer, expert_id).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "tv quant extract",
            format!("logical expert origin_id {expert_id} not found on layer {layer}"),
        )
    })?;

    let donor_ref = Path::new(out)
        .strip_prefix(ws_dir)
        .ok()
        .and_then(|p| p.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("donors/layer{layer}_origin{expert_id}.tvd"));

    let record = PersistedDonorRecord {
        donor_ref: donor_ref.clone(),
        layer: Some(layer),
        origin_id: Some(expert_id),
        intermediate_dim: exp.intermediate_dim,
        hidden_dim: exp.hidden_dim,
        swiglu_limit: exp.swiglu_limit,
        gate_hex: encode_hex_bytes(&exp.gate),
        up_hex: encode_hex_bytes(&exp.up),
        down_hex: encode_hex_bytes(&exp.down),
        router_row: exp.router_row.clone(),
        router_bias: exp.router_bias,
        logical_content_digest: exp.logical_content_digest(),
    };
    let json = canonical_json_string(&record)?;
    let ws_json_path = ws_dir.join(WORKSPACE_FILE_NAME);
    write_out_if_not_dry_run(Some(out), &[&ws_json_path], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_edit(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let ws = flag_val(args, "--workspace").ok_or(CoreError::Config(
        "tv quant edit requires --workspace <dir>",
    ))?;
    reject_remote_uri(ws, flags.offline, "tv quant edit")?;

    let ws_dir = Path::new(ws);
    let mut persisted = load_persisted_workspace(ws_dir)?;
    let mut live = replay_workspace_at_revision(ws_dir, &persisted, None)?;
    let out = flag_val(args, "--out");

    // Mode 1: `--undo <steps>`
    if let Some(undo_steps) = parse_usize_flag(args, "--undo")? {
        let pre_rev = live.revision();
        let pre_sha = live.workspace_sha256();
        let restored_sha = live.undo(undo_steps)?;
        let new_rev = live.revision();

        if !flags.dry_run {
            let keep_len = persisted.committed_patches.len().saturating_sub(undo_steps);
            persisted.committed_patches.truncate(keep_len);
            persisted.revision = new_rev;
            persisted.current_digest = restored_sha;
            let ws_json = canonical_json_string(&persisted)?;
            write_bytes_synced(&ws_dir.join(WORKSPACE_FILE_NAME), ws_json.as_bytes())?;
        }

        let canonical_digest = canonical_cli_parity_digest(
            "quant_edit_undo",
            &[
                ("dry_run", if flags.dry_run { "true" } else { "false" }),
                ("new_revision", &new_rev.to_string()),
                ("old_revision", &pre_rev.to_string()),
                ("restored_digest", &restored_sha.to_hex()),
            ],
        );
        let doc = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "edit",
            "mode": "undo",
            "steps": undo_steps,
            "old_revision": pre_rev,
            "new_revision": if flags.dry_run { pre_rev } else { new_rev },
            "pre_digest": pre_sha,
            "restored_digest": restored_sha,
            "dry_run": flags.dry_run,
            "committed": !flags.dry_run,
            "status": if flags.dry_run { "DRY_RUN_ONLY" } else { "UNDONE" },
            "canonical_digest": canonical_digest,
        });
        let json = canonical_json_string(&doc)?;
        write_out_if_not_dry_run(
            out,
            &[&ws_dir.join(WORKSPACE_FILE_NAME)],
            &json,
            flags.dry_run,
        )?;
        return Ok(json);
    }

    // Mode 2: `--patch <file>` with `--dry-run` or `--commit --expect-revision <N>`
    let patch_arg = flag_val(args, "--patch").ok_or(CoreError::Config(
        "tv quant edit requires --patch <tv-ds-edit.json> or --undo <steps>",
    ))?;
    reject_remote_uri(patch_arg, flags.offline, "tv quant edit --patch")?;
    let patch_path = Path::new(patch_arg);
    let raw_patch = fs::read_to_string(patch_path)
        .map_err(|err| CoreError::IoError(format!("read edit patch: {err}")))?;
    let mut patch = Ds41EditPatch::from_json_str(&raw_patch)?;

    // Orthogonal flag enforcement: ONLY `--allow-requantize` can authorize requantization from CLI.
    if flags.allow_requantize {
        patch.allow_requantize = true;
    }

    let expect_rev = parse_u64_flag(args, "--expect-revision")?;
    let commit_requested = has_flag(args, "--commit");
    if let Some(exp) = expect_rev
        && exp != live.revision()
    {
        return Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "tv quant edit",
            format!(
                "CAS revision conflict: --expect-revision {exp} != current workspace revision {}",
                live.revision()
            ),
        ));
    }

    register_referenced_donors_from_disk(ws_dir, &patch, &mut live)?;
    let draft = live.stage_draft(patch.clone())?;
    let checked = live.check_draft(&draft)?;

    if flags.dry_run || !commit_requested {
        let canonical_digest = canonical_cli_parity_digest(
            "quant_edit_dry_run",
            &[
                ("base_revision", &checked.base_revision.to_string()),
                (
                    "operations_checked",
                    &checked.operations_checked.to_string(),
                ),
                ("post_digest", &checked.post_digest.to_hex()),
                ("pre_digest", &checked.pre_digest.to_hex()),
            ],
        );
        let doc = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "edit",
            "phase": "Checked",
            "dry_run": true,
            "committed": false,
            "activatable": false,
            "status": "DRY_RUN_ONLY",
            "base_revision": checked.base_revision,
            "pre_digest": checked.pre_digest,
            "post_digest": checked.post_digest,
            "operations_checked": checked.operations_checked,
            "canonical_digest": canonical_digest,
        });
        return canonical_json_string(&doc);
    }

    let expected_rev = expect_rev.ok_or(CoreError::Config(
        "tv quant edit --commit requires explicit --expect-revision <rev> CAS precondition",
    ))?;
    let receipt = live.commit_checked(checked, expected_rev)?;

    persisted.committed_patches.push(patch);
    persisted.revision = receipt.new_revision;
    persisted.current_digest = receipt.post_digest;
    let ws_json = canonical_json_string(&persisted)?;
    write_bytes_synced(&ws_dir.join(WORKSPACE_FILE_NAME), ws_json.as_bytes())?;

    let canonical_digest = canonical_cli_parity_digest(
        "quant_edit_commit",
        &[
            ("new_revision", &receipt.new_revision.to_string()),
            ("old_revision", &receipt.old_revision.to_string()),
            ("post_digest", &receipt.post_digest.to_hex()),
            ("pre_digest", &receipt.pre_digest.to_hex()),
        ],
    );
    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "edit",
        "phase": match receipt.phase {
            EditTransactionPhase::Committed => "Committed",
            EditTransactionPhase::Checked => "Checked",
            EditTransactionPhase::Draft => "Draft",
            EditTransactionPhase::Workspace => "Workspace",
        },
        "dry_run": false,
        "committed": true,
        "status": "COMMITTED",
        "old_revision": receipt.old_revision,
        "new_revision": receipt.new_revision,
        "pre_digest": receipt.pre_digest,
        "post_digest": receipt.post_digest,
        "canonical_digest": canonical_digest,
    });
    let json = canonical_json_string(&doc)?;
    write_out_if_not_dry_run(out, &[patch_path], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_compose(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let ws = flag_val(args, "--workspace").ok_or(CoreError::Config(
        "tv quant compose requires --workspace <dir>",
    ))?;
    let out = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv quant compose requires --out <dir>"))?;
    let rev = parse_u64_flag(args, "--revision")?;
    reject_remote_uri(ws, flags.offline, "tv quant compose")?;
    reject_remote_uri(out, flags.offline, "tv quant compose --out")?;

    let ws_dir = Path::new(ws);
    let out_path = Path::new(out);
    let persisted = load_persisted_workspace(ws_dir)?;
    let live = replay_workspace_at_revision(ws_dir, &persisted, rev)?;
    let composed_rev = live.revision();
    let workspace_sha256 = live.workspace_sha256();

    let mut layers = Vec::with_capacity(persisted.num_backbone_layers);
    for lid in 0..persisted.num_backbone_layers {
        let Some(layer) = live.layer(lid) else {
            continue;
        };
        let mut experts = Vec::with_capacity(layer.experts.len());
        for exp in layer.experts.values() {
            experts.push(ComposedExpertEntry {
                origin_id: exp.origin_id,
                alive: exp.alive,
                pruned: exp.pruned,
                format_key: exp.format_key.clone(),
                alignment_bytes: exp.alignment_bytes,
                gate_hex: encode_hex_bytes(&exp.gate),
                up_hex: encode_hex_bytes(&exp.up),
                down_hex: encode_hex_bytes(&exp.down),
                router_row: exp.router_row.clone(),
                router_bias: exp.router_bias,
                logical_content_digest: exp.logical_content_digest(),
            });
        }
        layers.push(ComposedLayerEntry {
            layer_id: layer.layer_id,
            shared_expert_present: layer.shared_expert_present,
            physical_order: layer.physical_order.clone(),
            experts,
        });
    }

    let graph_ref = Digest::hash_domain(
        "ds41_composed_graph",
        format!("{}:{}", persisted.family, persisted.source_digest.to_hex()).as_bytes(),
    );
    let binding_id = Digest::hash_domain(
        "ds41_composed_binding",
        format!("{}:rev={composed_rev}", workspace_sha256.to_hex()).as_bytes(),
    );
    let canonical_digest = canonical_cli_parity_digest(
        "quant_compose",
        &[
            ("binding_id", &binding_id.to_hex()),
            ("family", &persisted.family),
            ("graph_ref", &graph_ref.to_hex()),
            ("revision", &composed_rev.to_string()),
            ("workspace_sha256", &workspace_sha256.to_hex()),
        ],
    );

    let spec = ComposedQuantSpec {
        schema: COMPOSED_SPEC_SCHEMA_V1.to_string(),
        model_family: persisted.family.clone(),
        source_model_rev: persisted.source_model_rev.clone(),
        revision: composed_rev,
        workspace_sha256,
        graph_ref,
        binding_id,
        layers,
        engram_tables: persisted.engram_tables.clone(),
        context_baseline_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
        canonical_digest,
    };

    let spec_json = canonical_json_string(&spec)?;
    if !flags.dry_run {
        guard_non_overlapping_dir(out_path, &[ws_dir])?;
        fs::create_dir_all(out_path.join("engram"))
            .map_err(|err| CoreError::IoError(format!("mkdir composed engram: {err}")))?;
        for tbl in &persisted.engram_tables {
            let w_bytes = fs::read(ws_dir.join(&tbl.weight_rel_path))
                .map_err(|err| CoreError::IoError(format!("read engram weights: {err}")))?;
            let s_bytes = fs::read(ws_dir.join(&tbl.scale_rel_path))
                .map_err(|err| CoreError::IoError(format!("read engram scales: {err}")))?;
            write_bytes_synced(&out_path.join(&tbl.weight_rel_path), &w_bytes)?;
            write_bytes_synced(&out_path.join(&tbl.scale_rel_path), &s_bytes)?;
        }
        write_bytes_synced(
            &out_path.join(COMPOSED_SPEC_FILE_NAME),
            spec_json.as_bytes(),
        )?;
    }

    let summary = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "compose",
        "model_family": spec.model_family,
        "revision": spec.revision,
        "workspace_sha256": spec.workspace_sha256,
        "graph_ref": spec.graph_ref,
        "binding_id": spec.binding_id,
        "layer_count": spec.layers.len(),
        "engram_table_count": spec.engram_tables.len(),
        "dry_run": flags.dry_run,
        "persisted": !flags.dry_run,
        "status": if flags.dry_run { "DRY_RUN_ONLY" } else { "COMPOSED" },
        "canonical_digest": spec.canonical_digest,
    });
    canonical_json_string(&summary)
}

pub(crate) fn load_composed_spec(dir: &Path) -> CoreResult<ComposedQuantSpec> {
    let raw = fs::read_to_string(dir.join(COMPOSED_SPEC_FILE_NAME))
        .map_err(|err| CoreError::IoError(format!("read composed.spec.json: {err}")))?;
    let spec: ComposedQuantSpec = serde_json::from_str(&raw).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli_ds41::load_composed_spec",
            format!("invalid composed.spec.json: {err}"),
        )
    })?;
    if spec.schema != COMPOSED_SPEC_SCHEMA_V1 {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "quant_cli_ds41::load_composed_spec",
            format!("unsupported composed spec schema `{}`", spec.schema),
        ));
    }
    Ok(spec)
}

pub(crate) fn compare_workspaces_logical(
    left: &Path,
    right: &Path,
) -> CoreResult<LogicalDiffSummary> {
    let lp = load_persisted_workspace(left)?;
    let rp = load_persisted_workspace(right)?;
    let ll = replay_workspace_at_revision(left, &lp, None)?;
    let rl = replay_workspace_at_revision(right, &rp, None)?;

    let mut l_map = BTreeMap::new();
    let mut r_map = BTreeMap::new();
    for lid in 0..lp.num_backbone_layers {
        if let Some(layer) = ll.layer(lid) {
            for (&oid, exp) in &layer.experts {
                l_map.insert(format!("L{lid}.origin_{oid}"), exp.logical_content_digest());
            }
        }
    }
    for lid in 0..rp.num_backbone_layers {
        if let Some(layer) = rl.layer(lid) {
            for (&oid, exp) in &layer.experts {
                r_map.insert(format!("L{lid}.origin_{oid}"), exp.logical_content_digest());
            }
        }
    }

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    for (k, rv) in &r_map {
        match l_map.get(k) {
            None => added.push(k.clone()),
            Some(lv) if lv != rv => modified.push(k.clone()),
            Some(_) => {}
        }
    }
    for k in l_map.keys() {
        if !r_map.contains_key(k) {
            removed.push(k.clone());
        }
    }

    let l_eng: BTreeMap<u32, (Digest, Digest)> = lp
        .engram_tables
        .iter()
        .map(|e| (e.layer_id, (e.weight_sha256, e.scale_sha256)))
        .collect();
    let r_eng: BTreeMap<u32, (Digest, Digest)> = rp
        .engram_tables
        .iter()
        .map(|e| (e.layer_id, (e.weight_sha256, e.scale_sha256)))
        .collect();
    let eng_layers: BTreeSet<u32> = l_eng.keys().chain(r_eng.keys()).copied().collect();
    let modified_engram: Vec<u32> = eng_layers
        .into_iter()
        .filter(|lid| l_eng.get(lid) != r_eng.get(lid))
        .collect();

    Ok(LogicalDiffSummary {
        logical_equal: added.is_empty()
            && removed.is_empty()
            && modified.is_empty()
            && modified_engram.is_empty(),
        added_logical_keys: added,
        removed_logical_keys: removed,
        modified_logical_keys: modified,
        modified_engram_layers: modified_engram,
    })
}

pub(crate) fn guard_non_overlapping_dir(out_dir: &Path, inputs: &[&Path]) -> CoreResult<()> {
    let mut guard = OutputAliasGuard::new();
    for inp in inputs {
        if inp.exists() {
            guard.add_input_path(inp)?;
        }
    }
    guard.guard_output_dir(out_dir, &[])?;
    if out_dir.exists() {
        let mut iter = fs::read_dir(out_dir).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_cli_ds41::guard_non_overlapping_dir",
                format!("output directory exists and is unreadable: {err}"),
            )
        })?;
        if iter.next().is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_cli_ds41::guard_non_overlapping_dir",
                "output directory already exists and is non-empty; refusing overwrite",
            ));
        }
    }
    Ok(())
}

pub(crate) fn build_composed_spec_from_workspace(
    ws_dir: &Path,
) -> CoreResult<(ComposedQuantSpec, PathBuf)> {
    let persisted = load_persisted_workspace(ws_dir)?;
    let live = replay_workspace_at_revision(ws_dir, &persisted, None)?;
    let composed_rev = live.revision();
    let workspace_sha256 = live.workspace_sha256();
    let mut layers = Vec::with_capacity(persisted.num_backbone_layers);
    for lid in 0..persisted.num_backbone_layers {
        let Some(layer) = live.layer(lid) else {
            continue;
        };
        let mut experts = Vec::with_capacity(layer.experts.len());
        for exp in layer.experts.values() {
            experts.push(ComposedExpertEntry {
                origin_id: exp.origin_id,
                alive: exp.alive,
                pruned: exp.pruned,
                format_key: exp.format_key.clone(),
                alignment_bytes: exp.alignment_bytes,
                gate_hex: encode_hex_bytes(&exp.gate),
                up_hex: encode_hex_bytes(&exp.up),
                down_hex: encode_hex_bytes(&exp.down),
                router_row: exp.router_row.clone(),
                router_bias: exp.router_bias,
                logical_content_digest: exp.logical_content_digest(),
            });
        }
        layers.push(ComposedLayerEntry {
            layer_id: layer.layer_id,
            shared_expert_present: layer.shared_expert_present,
            physical_order: layer.physical_order.clone(),
            experts,
        });
    }
    let graph_ref = Digest::hash_domain(
        "ds41_composed_graph",
        format!("{}:{}", persisted.family, persisted.source_digest.to_hex()).as_bytes(),
    );
    let binding_id = Digest::hash_domain(
        "ds41_composed_binding",
        format!("{}:rev={composed_rev}", workspace_sha256.to_hex()).as_bytes(),
    );
    let canonical_digest = canonical_cli_parity_digest(
        "quant_compose",
        &[
            ("binding_id", &binding_id.to_hex()),
            ("family", &persisted.family),
            ("graph_ref", &graph_ref.to_hex()),
            ("revision", &composed_rev.to_string()),
            ("workspace_sha256", &workspace_sha256.to_hex()),
        ],
    );
    Ok((
        ComposedQuantSpec {
            schema: COMPOSED_SPEC_SCHEMA_V1.to_string(),
            model_family: persisted.family,
            source_model_rev: persisted.source_model_rev,
            revision: composed_rev,
            workspace_sha256,
            graph_ref,
            binding_id,
            layers,
            engram_tables: persisted.engram_tables,
            context_baseline_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
            canonical_digest,
        },
        ws_dir.to_path_buf(),
    ))
}
