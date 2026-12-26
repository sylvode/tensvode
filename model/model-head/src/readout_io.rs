//! HuggingFace `JevForDecision` / `autotrust/JEV` compatible `readout.safetensors` +
//! `decision_config.json` importer and exporter with strict SHA-256 verification.
//!
//! Converts losslessly between `readout.safetensors` + `decision_config.json` and
//! `tv-compose-head-v1` ([`JevCandidateScoringHead`]) / `tv-compose-jev-v2`
//! ([`JevMoRDecisionHead`] / [`HeadBundle`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1, TV_NATIVE_DIRECT_HEAD_SCHEMA_V1,
    TV_NATIVE_ROUTER_HEAD_SCHEMA_V1, reject_duplicate_json_keys, sha256_hex,
};

use crate::compose_heads::JevCandidateScoringHead;
use crate::direct_policy::JointChoiceHeadC1;
use crate::jev_forecast::{ForecastHeadV3, TV_JEV_FORECAST_SCHEMA_V3};
use crate::jev_mor::{JEV_DOMAIN_OBJECTIVE_NAMES, JevMoRDecisionHead, TV_COMPOSE_JEV_SCHEMA_V2};
use crate::route_policy::RoutePolicyHead;

pub const READOUT_SAFETENSORS_FILE: &str = "readout.safetensors";
pub const DECISION_CONFIG_FILE: &str = "decision_config.json";

/// Metadata stored in `decision_config.json` alongside `readout.safetensors`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionConfig {
    pub schema: String,
    pub architecture: String,
    pub hidden_dim: usize,
    pub action_dim: usize,
    pub calibration_temp: f32,
    pub gate_temp: f32,
    pub act_min_confidence: f32,
    pub escalate_threshold: f32,
    pub domain_names: Vec<String>,
    pub readout_sha256: String,
    pub bundle_id: String,
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub observer_spec_digest: String,
    pub provenance: String,
}

/// Receipt returned when exporting a `readout.safetensors` + `decision_config.json` directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutExportReceipt {
    pub schema: String,
    pub readout_sha256: String,
    pub config_sha256: String,
    pub tensor_count: usize,
    pub total_bytes: usize,
}

/// Pure-Rust SafeTensors encoder storing F32 tensors in canonical sorted-key order,
/// rejecting duplicate tensor names, dimension overflows, and non-finite weights.
pub fn encode_f32_safetensors(tensors: &[HeadTensorEntry]) -> CoreResult<Vec<u8>> {
    if tensors.is_empty() {
        return Err(CoreError::InvalidLayout(
            "cannot encode empty tensor list into readout.safetensors",
        ));
    }
    let mut seen = BTreeSet::new();
    for t in tensors {
        if !seen.insert(t.name.as_str()) {
            return Err(CoreError::InvalidLayout(
                "duplicate tensor key rejected during readout.safetensors export",
            ));
        }
    }
    let mut sorted: Vec<&HeadTensorEntry> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    let mut data_bytes = Vec::new();
    let mut header_entries = BTreeMap::new();
    for t in sorted {
        let expected_elems: usize = t
            .shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(CoreError::InvalidLayout("SafeTensors shape overflow"))?;
        if expected_elems != t.values.len() {
            return Err(CoreError::InvalidLayout(
                "SafeTensors tensor value count does not match shape",
            ));
        }
        if t.values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite value rejected during readout.safetensors export",
            ));
        }
        let start = data_bytes.len();
        for &v in &t.values {
            data_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let end = data_bytes.len();
        let mut meta = BTreeMap::new();
        meta.insert("dtype".to_string(), DocValue::Str("F32".to_string()));
        meta.insert(
            "shape".to_string(),
            DocValue::Array(t.shape.iter().map(|&d| DocValue::Int(d as i64)).collect()),
        );
        meta.insert(
            "data_offsets".to_string(),
            DocValue::Array(vec![DocValue::Int(start as i64), DocValue::Int(end as i64)]),
        );
        header_entries.insert(t.name.clone(), DocValue::Table(meta));
    }
    let header_json = DocValue::Table(header_entries).to_canonical_json();
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_bytes.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data_bytes);
    Ok(out)
}

/// Pure-Rust SafeTensors decoder supporting `F32`, `F16`, and `BF16` tensors.
pub fn decode_safetensors_to_f32(raw: &[u8]) -> CoreResult<Vec<HeadTensorEntry>> {
    if raw.len() < 8 {
        return Err(CoreError::ArtifactCorrupted(
            "readout.safetensors shorter than 8-byte header length",
        ));
    }
    let hdr_len = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]) as usize;
    let payload_offset = 8_usize
        .checked_add(hdr_len)
        .ok_or(CoreError::ArtifactCorrupted(
            "readout.safetensors header length overflow",
        ))?;
    if payload_offset > raw.len() || hdr_len > 16 * 1024 * 1024 {
        return Err(CoreError::ArtifactCorrupted(
            "readout.safetensors header exceeds file bounds",
        ));
    }
    let hdr_str = std::str::from_utf8(&raw[8..payload_offset])
        .map_err(|_| CoreError::ArtifactCorrupted("readout.safetensors header is not UTF-8"))?;
    reject_duplicate_json_keys(hdr_str).map_err(|_| {
        CoreError::ArtifactCorrupted("duplicate JSON key in readout.safetensors header")
    })?;
    let doc = parse_json_doc(hdr_str)
        .map_err(|_| CoreError::ArtifactCorrupted("readout.safetensors header invalid JSON"))?;
    let tbl = doc.as_table().ok_or(CoreError::ArtifactCorrupted(
        "readout.safetensors header must be JSON object",
    ))?;
    let payload = &raw[payload_offset..];
    let mut tensors = Vec::new();
    for (name, val) in tbl {
        if name == "__metadata__" {
            continue;
        }
        let dtype =
            val.get("dtype")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors entry missing dtype",
                ))?;
        let shape_arr =
            val.get("shape")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors entry missing shape",
                ))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_usize().ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors shape dimension must be non-negative int",
            ))?);
        }
        let offsets = val.get("data_offsets").and_then(DocValue::as_array).ok_or(
            CoreError::ArtifactCorrupted("SafeTensors entry missing data_offsets"),
        )?;
        if offsets.len() != 2 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets must have 2 elements",
            ));
        }
        let start = offsets[0].as_usize().ok_or(CoreError::ArtifactCorrupted(
            "invalid SafeTensors start offset",
        ))?;
        let end = offsets[1].as_usize().ok_or(CoreError::ArtifactCorrupted(
            "invalid SafeTensors end offset",
        ))?;
        if start > end || end > payload.len() {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets out of payload bounds",
            ));
        }
        let slice = &payload[start..end];
        let values = match dtype {
            "F32" => {
                if slice.len() % 4 != 0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "F32 tensor byte length not multiple of 4",
                    ));
                }
                slice
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>()
            }
            "BF16" => {
                if slice.len() % 2 != 0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "BF16 tensor byte length not multiple of 2",
                    ));
                }
                slice
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                        f32::from_bits(bits)
                    })
                    .collect::<Vec<_>>()
            }
            "F16" => {
                if slice.len() % 2 != 0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "F16 tensor byte length not multiple of 2",
                    ));
                }
                slice
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect::<Vec<_>>()
            }
            _ => {
                return Err(CoreError::Unsupported(
                    "unsupported readout.safetensors tensor dtype (expected F32/F16/BF16)",
                ));
            }
        };
        let expected_elems: usize = shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors shape overflow"))?;
        if values.len() != expected_elems || values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors tensor element count mismatch or non-finite values",
            ));
        }
        tensors.push(HeadTensorEntry {
            name: name.clone(),
            shape,
            values,
        });
    }
    Ok(tensors)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = -14_i32;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f32_exp | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (frac << 13))
    } else {
        let f32_exp = (exp + 112) << 23;
        f32::from_bits(sign | f32_exp | (frac << 13))
    }
}

fn write_and_sync_file(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let mut f = File::create(path)
        .map_err(|e| CoreError::IoError(format!("create {}: {e}", path.display())))?;
    f.write_all(bytes)
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))?;
    f.sync_all()
        .map_err(|e| CoreError::IoError(format!("sync {}: {e}", path.display())))
}

/// Exports any validated [`HeadBundle`] (`tv-compose-head-v1`, `tv-compose-jev-v2`, or
/// `tv-jev-forecast/v3`) transactionally to `readout.safetensors` + `decision_config.json`.
///
/// Validates schema, dimensions, keys, and finiteness BEFORE touching the filesystem, writes into
/// a same-filesystem staging directory with `sync_all()`, verifies strict reload, and commits
/// atomically so failed exports leave zero partial `readout.safetensors` files (`D02` / `F04`).
pub fn export_head_bundle_to_readout_dir(
    bundle: &HeadBundle,
    dir: &Path,
) -> CoreResult<ReadoutExportReceipt> {
    if !bundle.calibration_temp.is_finite() || bundle.calibration_temp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "HeadBundle calibration_temp must be finite and > 0",
        ));
    }
    let (
        architecture,
        hidden_dim,
        latent_dim_opt,
        action_dim,
        gate_temp,
        act_min_conf,
        esc_thr,
        domain_names,
    ) = match bundle.schema.as_str() {
        TV_COMPOSE_HEAD_SCHEMA_V1 => {
            let v1 = JevCandidateScoringHead::from_head_bundle(bundle)?;
            (
                "JevForDecision",
                v1.hidden_dim,
                None,
                v1.action_dim,
                1.0_f32,
                0.5_f32,
                0.5_f32,
                Vec::new(),
            )
        }
        TV_COMPOSE_JEV_SCHEMA_V2 => {
            let mor = JevMoRDecisionHead::from_head_bundle(bundle)?;
            (
                "JevMoRForDecision",
                mor.hidden_dim,
                None,
                mor.action_dim,
                mor.gate_temp,
                mor.act_min_confidence,
                mor.escalate_threshold,
                JEV_DOMAIN_OBJECTIVE_NAMES
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect::<Vec<_>>(),
            )
        }
        TV_JEV_FORECAST_SCHEMA_V3 => {
            let v3 = ForecastHeadV3::from_head_bundle(bundle)?;
            (
                "JevForecastHeadV3",
                v3.hidden_dim,
                Some(v3.latent_dim),
                v3.action_dim,
                1.0_f32,
                0.5_f32,
                0.5_f32,
                Vec::new(),
            )
        }
        TV_NATIVE_DIRECT_HEAD_SCHEMA_V1 => {
            let c1 = JointChoiceHeadC1::from_head_bundle(bundle)?;
            (
                "NativeJointChoiceHeadC1",
                c1.hidden_dim,
                None,
                c1.k_max,
                1.0_f32,
                0.5_f32,
                0.5_f32,
                Vec::new(),
            )
        }
        TV_NATIVE_ROUTER_HEAD_SCHEMA_V1 => {
            let router = RoutePolicyHead::from_head_bundle(bundle)?;
            (
                "NativeRoutePolicyHead",
                router.hidden_dim,
                Some(router.proj_dim),
                crate::route_policy::NUM_COMPUTE_ROUTES,
                1.0_f32,
                router.min_direct_confidence.clamp(0.0, 1.0),
                0.5_f32,
                Vec::new(),
            )
        }
        _ => {
            return Err(CoreError::ArtifactVerify(
                "unsupported HeadBundle schema for readout export (expected v1, v2, v3, or native direct/router)",
            ));
        }
    };

    let st_bytes = encode_f32_safetensors(&bundle.tensors)?;
    let readout_sha256 = sha256_hex(&st_bytes);

    let mut cfg = BTreeMap::new();
    cfg.insert("schema".to_string(), DocValue::Str(bundle.schema.clone()));
    cfg.insert(
        "architecture".to_string(),
        DocValue::Str(architecture.to_string()),
    );
    cfg.insert("hidden_dim".to_string(), DocValue::Int(hidden_dim as i64));
    if let Some(ld) = latent_dim_opt {
        cfg.insert("latent_dim".to_string(), DocValue::Int(ld as i64));
    }
    cfg.insert("action_dim".to_string(), DocValue::Int(action_dim as i64));
    cfg.insert(
        "calibration_temp".to_string(),
        DocValue::Float(f64::from(bundle.calibration_temp)),
    );
    cfg.insert(
        "gate_temp".to_string(),
        DocValue::Float(f64::from(gate_temp)),
    );
    cfg.insert(
        "act_min_confidence".to_string(),
        DocValue::Float(f64::from(act_min_conf)),
    );
    cfg.insert(
        "escalate_threshold".to_string(),
        DocValue::Float(f64::from(esc_thr)),
    );
    cfg.insert(
        "domain_names".to_string(),
        DocValue::Array(domain_names.into_iter().map(DocValue::Str).collect()),
    );
    cfg.insert(
        "readout_sha256".to_string(),
        DocValue::Str(readout_sha256.clone()),
    );
    cfg.insert(
        "bundle_id".to_string(),
        DocValue::Str(bundle.bundle_id.clone()),
    );
    cfg.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(bundle.base_content_sha256.clone()),
    );
    cfg.insert(
        "graph_semantic_digest".to_string(),
        DocValue::Str(bundle.graph_semantic_digest.clone()),
    );
    cfg.insert(
        "observer_spec_digest".to_string(),
        DocValue::Str(bundle.observer_spec_digest.clone()),
    );
    cfg.insert(
        "provenance".to_string(),
        DocValue::Str(bundle.provenance.clone()),
    );

    let cfg_json = DocValue::Table(cfg).to_canonical_json();
    let config_sha256 = sha256_hex(cfg_json.as_bytes());

    let parent = dir.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir_tag = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("readout");
    let staging = parent.join(format!(".staging_{dir_tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;

    let stage_result = (|| -> CoreResult<()> {
        write_and_sync_file(&staging.join(READOUT_SAFETENSORS_FILE), &st_bytes)?;
        write_and_sync_file(&staging.join(DECISION_CONFIG_FILE), cfg_json.as_bytes())?;
        let (reloaded, reloaded_cfg) = import_readout_dir_to_head_bundle(&staging)?;
        if reloaded.schema != bundle.schema || reloaded_cfg.readout_sha256 != readout_sha256 {
            return Err(CoreError::ArtifactVerify(
                "staged readout self-verification mismatch",
            ));
        }
        Ok(())
    })();

    if let Err(err) = stage_result {
        let _ = fs::remove_dir_all(&staging);
        return Err(err);
    }

    if dir.exists() {
        let st_tmp = dir.join(".readout.safetensors.tmp");
        let cfg_tmp = dir.join(".decision_config.json.tmp");
        if let Err(err) = (|| -> CoreResult<()> {
            write_and_sync_file(&st_tmp, &st_bytes)?;
            write_and_sync_file(&cfg_tmp, cfg_json.as_bytes())?;
            fs::rename(&st_tmp, dir.join(READOUT_SAFETENSORS_FILE))
                .map_err(|e| CoreError::IoError(format!("atomic rename readout: {e}")))?;
            fs::rename(&cfg_tmp, dir.join(DECISION_CONFIG_FILE))
                .map_err(|e| CoreError::IoError(format!("atomic rename decision_config: {e}")))?;
            Ok(())
        })() {
            let _ = fs::remove_file(&st_tmp);
            let _ = fs::remove_file(&cfg_tmp);
            let _ = fs::remove_dir_all(&staging);
            return Err(err);
        }
        let _ = fs::remove_dir_all(&staging);
    } else if let Err(e) = fs::rename(&staging, dir) {
        let _ = fs::remove_dir_all(&staging);
        return Err(CoreError::IoError(format!(
            "commit staged readout dir {}: {e}",
            dir.display()
        )));
    }

    Ok(ReadoutExportReceipt {
        schema: bundle.schema.clone(),
        readout_sha256,
        config_sha256,
        tensor_count: bundle.tensors.len(),
        total_bytes: st_bytes.len(),
    })
}

/// Imports a `readout.safetensors` + `decision_config.json` directory (verifying SHA-256,
/// duplicate keys, unknown keys, and strict schema rules) into a validated [`HeadBundle`]
/// (`tv-compose-head-v1`, `tv-compose-jev-v2`, or `tv-jev-forecast/v3`).
pub fn import_readout_dir_to_head_bundle(dir: &Path) -> CoreResult<(HeadBundle, DecisionConfig)> {
    for fname in [DECISION_CONFIG_FILE, READOUT_SAFETENSORS_FILE] {
        let p = dir.join(fname);
        let sym_meta = fs::symlink_metadata(&p)
            .map_err(|e| CoreError::IoError(format!("stat {}: {e}", p.display())))?;
        if sym_meta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "readout directory files must not be symlinks",
            ));
        }
    }
    let cfg_path = dir.join(DECISION_CONFIG_FILE);
    let st_path = dir.join(READOUT_SAFETENSORS_FILE);
    let cfg_raw = fs::read_to_string(&cfg_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", cfg_path.display())))?;
    reject_duplicate_json_keys(&cfg_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("duplicate key in decision_config.json"))?;
    let st_raw = fs::read(&st_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", st_path.display())))?;
    let actual_sha = sha256_hex(&st_raw);

    let doc = parse_json_doc(&cfg_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed decision_config.json"))?;
    let tbl = doc.as_table().ok_or(CoreError::ArtifactCorrupted(
        "decision_config.json must be object",
    ))?;
    const KNOWN_CFG_KEYS: [&str; 19] = [
        "schema",
        "architecture",
        "hidden_dim",
        "latent_dim",
        "action_dim",
        "k_max",
        "proj_dim",
        "calibration_temp",
        "temperature",
        "gate_temp",
        "act_min_confidence",
        "escalate_threshold",
        "domain_names",
        "readout_sha256",
        "bundle_id",
        "base_content_sha256",
        "graph_semantic_digest",
        "observer_spec_digest",
        "provenance",
    ];
    for k in tbl.keys() {
        if !KNOWN_CFG_KEYS.contains(&k.as_str()) {
            return Err(CoreError::InvalidLayout(
                "unknown field in decision_config.json",
            ));
        }
    }
    let get_str = |k: &str, default: &str| -> String {
        doc.get(k)
            .and_then(DocValue::as_str)
            .map_or_else(|| default.to_string(), ToOwned::to_owned)
    };
    let expected_sha = get_str("readout_sha256", "");
    if !expected_sha.is_empty() && expected_sha != actual_sha {
        return Err(CoreError::ArtifactVerify(
            "readout.safetensors SHA-256 mismatch against decision_config.json",
        ));
    }

    let mut tensors = decode_safetensors_to_f32(&st_raw)?;
    let explicit_schema = doc.get("schema").and_then(DocValue::as_str);
    let schema = match explicit_schema {
        Some(s) => s.to_string(),
        None => {
            // Legacy v1/v2 auto-detection ONLY; v3 MUST NEVER be inferred from generic `weight` keys (`D02`).
            let has_mor = tensors.iter().any(|t| t.name == "experts.weight");
            if has_mor {
                TV_COMPOSE_JEV_SCHEMA_V2.to_string()
            } else {
                TV_COMPOSE_HEAD_SCHEMA_V1.to_string()
            }
        }
    };
    if schema == TV_COMPOSE_HEAD_SCHEMA_V1 {
        // Support HuggingFace `autotrust/JEV` tensor aliases strictly on v1 (`readout.weight` -> `weight`).
        for t in &mut tensors {
            if t.name == "readout.weight" {
                t.name = "weight".to_string();
            } else if t.name == "readout.bias" {
                t.name = "bias".to_string();
            }
        }
    }
    let mut seen_after_alias = BTreeSet::new();
    for t in &tensors {
        if !seen_after_alias.insert(t.name.as_str()) {
            return Err(CoreError::InvalidLayout(
                "duplicate tensor name in readout.safetensors",
            ));
        }
    }

    let raw_temp = doc
        .get("calibration_temp")
        .or_else(|| doc.get("temperature"))
        .and_then(DocValue::as_f64)
        .unwrap_or(1.0);
    if !raw_temp.is_finite() || raw_temp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "decision_config.json calibration_temp must be finite and > 0",
        ));
    }
    let calibration_temp = raw_temp as f32;
    let gate_temp = doc
        .get("gate_temp")
        .and_then(DocValue::as_f64)
        .map_or(1.0_f32, |v| v as f32)
        .max(1e-4);
    let act_min_confidence = doc
        .get("act_min_confidence")
        .and_then(DocValue::as_f64)
        .map_or(0.5_f32, |v| (v as f32).clamp(0.0, 1.0));
    let escalate_threshold = doc
        .get("escalate_threshold")
        .and_then(DocValue::as_f64)
        .map_or(0.5_f32, |v| (v as f32).clamp(0.0, 1.0));

    if schema == TV_COMPOSE_JEV_SCHEMA_V2 && !tensors.iter().any(|t| t.name == "meta.params") {
        tensors.push(HeadTensorEntry {
            name: "meta.params".to_string(),
            shape: vec![3],
            values: vec![gate_temp, act_min_confidence, escalate_threshold],
        });
    }

    let candidate_codec_version = match schema.as_str() {
        TV_COMPOSE_HEAD_SCHEMA_V1
        | TV_NATIVE_DIRECT_HEAD_SCHEMA_V1
        | TV_NATIVE_ROUTER_HEAD_SCHEMA_V1 => 1,
        TV_COMPOSE_JEV_SCHEMA_V2 => 2,
        TV_JEV_FORECAST_SCHEMA_V3 => 3,
        _ => {
            return Err(CoreError::ArtifactVerify(
                "unsupported schema in decision_config.json (expected v1, v2, v3, or native direct/router)",
            ));
        }
    };

    let bundle = HeadBundle {
        schema: schema.clone(),
        bundle_id: get_str("bundle_id", "jev-readout-imported"),
        base_content_sha256: get_str("base_content_sha256", &"0".repeat(64)),
        graph_semantic_digest: get_str("graph_semantic_digest", &"0".repeat(64)),
        observer_spec_digest: get_str("observer_spec_digest", &"0".repeat(64)),
        candidate_codec_version,
        calibration_temp,
        provenance: get_str("provenance", "readout.safetensors"),
        tensors,
        signature_hex: None,
    };

    let (hidden_dim, action_dim) = match schema.as_str() {
        TV_COMPOSE_HEAD_SCHEMA_V1 => {
            let v1 = JevCandidateScoringHead::from_head_bundle(&bundle)?;
            (v1.hidden_dim, v1.action_dim)
        }
        TV_COMPOSE_JEV_SCHEMA_V2 => {
            let mor = JevMoRDecisionHead::from_head_bundle(&bundle)?;
            (mor.hidden_dim, mor.action_dim)
        }
        TV_JEV_FORECAST_SCHEMA_V3 => {
            // Explicitly forbid inferring v3 layout from v1 generic `weight` key (`D02`).
            if bundle.tensors.iter().any(|t| t.name == "weight") {
                return Err(CoreError::InvalidLayout(
                    "v3 readout cannot use legacy v1 generic `weight` tensor key",
                ));
            }
            let v3 = ForecastHeadV3::from_head_bundle(&bundle)?;
            if let Some(cfg_ld) = doc.get("latent_dim").and_then(DocValue::as_usize)
                && cfg_ld != v3.latent_dim
            {
                return Err(CoreError::InvalidLayout(
                    "v3 decision_config.json latent_dim mismatch vs readout tensors",
                ));
            }
            (v3.hidden_dim, v3.action_dim)
        }
        TV_NATIVE_DIRECT_HEAD_SCHEMA_V1 => {
            let c1 = JointChoiceHeadC1::from_head_bundle(&bundle)?;
            if let Some(km) = doc.get("k_max").and_then(DocValue::as_usize)
                && km != c1.k_max
            {
                return Err(CoreError::InvalidLayout(
                    "native direct head k_max mismatch vs readout tensors",
                ));
            }
            (c1.hidden_dim, c1.k_max)
        }
        TV_NATIVE_ROUTER_HEAD_SCHEMA_V1 => {
            let router = RoutePolicyHead::from_head_bundle(&bundle)?;
            if let Some(pd) = doc.get("proj_dim").and_then(DocValue::as_usize)
                && pd != router.proj_dim
            {
                return Err(CoreError::InvalidLayout(
                    "native router head proj_dim mismatch vs readout tensors",
                ));
            }
            (router.hidden_dim, crate::route_policy::NUM_COMPUTE_ROUTES)
        }
        _ => unreachable!(),
    };
    if let Some(cfg_hd) = doc.get("hidden_dim").and_then(DocValue::as_usize)
        && cfg_hd != hidden_dim
    {
        return Err(CoreError::InvalidLayout(
            "decision_config.json hidden_dim mismatch vs readout tensors",
        ));
    }
    if let Some(cfg_ad) = doc.get("action_dim").and_then(DocValue::as_usize)
        && cfg_ad != action_dim
    {
        return Err(CoreError::InvalidLayout(
            "decision_config.json action_dim mismatch vs readout tensors",
        ));
    }
    let domain_names = doc
        .get("domain_names")
        .and_then(DocValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(DocValue::as_str)
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let cfg = DecisionConfig {
        schema,
        architecture: get_str("architecture", "JevForDecision"),
        hidden_dim,
        action_dim,
        calibration_temp,
        gate_temp,
        act_min_confidence,
        escalate_threshold,
        domain_names,
        readout_sha256: actual_sha,
        bundle_id: bundle.bundle_id.clone(),
        base_content_sha256: bundle.base_content_sha256.clone(),
        graph_semantic_digest: bundle.graph_semantic_digest.clone(),
        observer_spec_digest: bundle.observer_spec_digest.clone(),
        provenance: bundle.provenance.clone(),
    };
    Ok((bundle, cfg))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "tv_readout_io_{tag}_{}_{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn readout_safetensors_v1_and_v2_roundtrip_and_sha_tamper_reject() {
        // 1. v2 JevMoRDecisionHead round-trip
        let mut mor = JevMoRDecisionHead::try_new_zero_init(4, 3, 1.5, 0.65).unwrap();
        mor.router_weight[0] = 0.75;
        mor.expert_proj[5] = -0.25;
        mor.domain_bias[6] = 1.25;
        mor.query_bias[0] = -0.5;
        let bundle_v2 = mor
            .to_head_bundle(
                "jev-mor-rt",
                "a".repeat(64),
                "b".repeat(64),
                "c".repeat(64),
                "unit-test",
            )
            .unwrap();
        let dir2 = tmp_dir("v2");
        let rcpt2 = export_head_bundle_to_readout_dir(&bundle_v2, &dir2).unwrap();
        assert_eq!(rcpt2.schema, TV_COMPOSE_JEV_SCHEMA_V2);
        let (imp_b2, imp_cfg2) = import_readout_dir_to_head_bundle(&dir2).unwrap();
        assert_eq!(imp_cfg2.readout_sha256, rcpt2.readout_sha256);
        assert_eq!(imp_cfg2.domain_names.len(), 8);
        let mor_back = JevMoRDecisionHead::from_head_bundle(&imp_b2).unwrap();
        assert_eq!(mor_back, mor);

        // Tamper 1 byte in readout.safetensors -> SHA-256 verification fails closed!
        let st_path = dir2.join(READOUT_SAFETENSORS_FILE);
        let mut bytes = fs::read(&st_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&st_path, &bytes).unwrap();
        assert!(matches!(
            import_readout_dir_to_head_bundle(&dir2),
            Err(CoreError::ArtifactVerify(_))
        ));
        let _ = fs::remove_dir_all(&dir2);

        // 2. v1 JevCandidateScoringHead round-trip + autotrust/JEV `readout.weight` alias import
        let mut v1 = JevCandidateScoringHead::new_zero_init(4, 2, 1.8);
        v1.proj_hidden = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8];
        v1.bias = vec![0.05, -0.05];
        let b1 = v1.to_head_bundle(
            "jev-v1-rt",
            "d".repeat(64),
            "e".repeat(64),
            "f".repeat(64),
            "v1",
        );
        let dir1 = tmp_dir("v1");
        let _ = export_head_bundle_to_readout_dir(&b1, &dir1).unwrap();
        let (imp_b1, imp_cfg1) = import_readout_dir_to_head_bundle(&dir1).unwrap();
        assert_eq!(imp_cfg1.schema, TV_COMPOSE_HEAD_SCHEMA_V1);
        let v1_back = JevCandidateScoringHead::from_head_bundle(&imp_b1).unwrap();
        assert_eq!(v1_back, v1);
        let _ = fs::remove_dir_all(&dir1);

        // 3. v3 ForecastHeadV3 strict round-trip + failed export leaves ZERO partial files (`F04`)
        let mut v3 =
            ForecastHeadV3::try_new(6, 4, 3, crate::TargetEncoderMode::Frozen, 123).unwrap();
        v3.calibration_temp = Some(1.25);
        let sha_base = "9".repeat(64);
        let b3 = v3
            .to_head_bundle(
                "jev-v3-rt",
                &sha_base,
                "8".repeat(64),
                "7".repeat(64),
                "trained_v3",
            )
            .unwrap();
        b3.validate_strict(&sha_base).unwrap();
        let dir3 = tmp_dir("v3");
        let rcpt3 = export_head_bundle_to_readout_dir(&b3, &dir3).unwrap();
        assert_eq!(rcpt3.schema, TV_JEV_FORECAST_SCHEMA_V3);
        let (imp_b3, imp_cfg3) = import_readout_dir_to_head_bundle(&dir3).unwrap();
        assert_eq!(imp_cfg3.schema, TV_JEV_FORECAST_SCHEMA_V3);
        let v3_back = ForecastHeadV3::from_head_bundle(&imp_b3).unwrap();
        assert_eq!(v3_back, v3);
        let _ = fs::remove_dir_all(&dir3);

        // Negative control: invalid/corrupt bundle export leaves target dir completely non-existent
        let mut bad_b3 = b3.clone();
        bad_b3.tensors.pop();
        let dir_fail = tmp_dir("v3_fail");
        assert!(export_head_bundle_to_readout_dir(&bad_b3, &dir_fail).is_err());
        assert!(
            !dir_fail.exists(),
            "failed readout export must leave zero partial files or directories"
        );

        // 4. Native C1 direct head & RoutePolicyHead round-trip cleanly
        let c1 = JointChoiceHeadC1::try_new_seeded(8, 6, 42).unwrap();
        let bc1 = c1
            .to_head_bundle(
                "c1-rt",
                &sha_base,
                "8".repeat(64),
                "7".repeat(64),
                "trained_c1",
            )
            .unwrap();
        bc1.validate_strict(&sha_base).unwrap();
        let dir_c1 = tmp_dir("c1");
        let _ = export_head_bundle_to_readout_dir(&bc1, &dir_c1).unwrap();
        let (imp_c1, _) = import_readout_dir_to_head_bundle(&dir_c1).unwrap();
        assert_eq!(JointChoiceHeadC1::from_head_bundle(&imp_c1).unwrap(), c1);
        let _ = fs::remove_dir_all(&dir_c1);

        let rhead = RoutePolicyHead::try_new_seeded(6, 3, 91).unwrap();
        let brh = rhead
            .to_head_bundle(
                "rt-rt",
                &sha_base,
                "8".repeat(64),
                "7".repeat(64),
                "trained_rt",
            )
            .unwrap();
        brh.validate_strict(&sha_base).unwrap();
        let dir_rh = tmp_dir("router");
        let _ = export_head_bundle_to_readout_dir(&brh, &dir_rh).unwrap();
        let (imp_rh, _) = import_readout_dir_to_head_bundle(&dir_rh).unwrap();
        assert_eq!(RoutePolicyHead::from_head_bundle(&imp_rh).unwrap(), rhead);
        let _ = fs::remove_dir_all(&dir_rh);
    }
}
