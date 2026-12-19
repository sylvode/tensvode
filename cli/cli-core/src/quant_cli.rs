//! `tv quant` unified quantization CLI suite (`Q42`, `Q47`, `Q48`, `Q67`, `Q73`, `Q74`, `Q78`).
//!
//! Dispatches all 20 quantization & DeepSeek-V4.1 subcommands:
//! `inspect`, `decompose`, `inventory`, `extract`, `edit`, `compose`, `calibrate`, `plan`,
//! `build`, `materialize`, `import`, `compile`, `verify`, `bench`, `migrate`, `diff`,
//! `stage`, `activate`, `rollback`, and `recover`.
//!
//! Enforces:
//! - Strictly orthogonal `--allow-requantize`, `--allow-lossy-export`, and `--fallback` switches.
//! - Hard `--offline` network URI refusal (`QuantErrorCode::ClosureIncomplete`, exit 58).
//! - `--dry-run` zero persistent filesystem side effects and refusal to mark `PASS` or activatable.
//! - Bit-identical `TVQ1:` canonical digests matching [`QuantSdkService`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest as Sha2Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::default_tvqpack_capabilities;
use tensvode_engine_builder::quant_pipeline_bridge::{
    TVQPACK_TENSOR_CATALOG_KEY, TvqTensorCatalog, scan_safetensors_dir_streaming,
};
use tensvode_engine_sdk::{
    FallbackPolicy, QuantSdkFlags, QuantSdkService, canonical_cli_parity_digest,
};
use tensvode_quant_bench::{EvidenceLevel, QuantVerifyReceipt, ReceiptStatus};
use tensvode_quant_pack::{
    Digest, ENGRAM_ROW_BYTES, ENGRAM_SCALE_ROW_BYTES, ENGRAM_WEIGHT_ROW_BYTES, MANIFEST_REL_PATH,
    SegmentKey, SegmentRole, VerifiedPackageHandle,
};

use crate::component_safety::{OutputAliasGuard, write_bytes_synced};

#[path = "quant_cli_ds41.rs"]
pub(crate) mod ds41;
#[path = "quant_cli_lifecycle.rs"]
pub(crate) mod lifecycle;
#[path = "quant_cli_migrate_bench.rs"]
pub(crate) mod migrate_bench;
#[path = "quant_cli_ops.rs"]
pub(crate) mod ops;
#[path = "quant_cli_stream.rs"]
pub(crate) mod stream;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[path = "quant_cli_tests.rs"]
mod tests;

/// Schema version tag emitted by `tv quant` CLI JSON envelopes.
pub const TV_QUANT_CLI_SCHEMA_V1: &str = "tv-quant-cli/v1";

/// Mandatory 1M context baseline (`1,048,576` tokens).
pub const TV_QUANT_BASELINE_CONTEXT_1M: u64 = tensvode_quant_bench::BASELINE_CONTEXT_TOKENS_1M;

/// Parsed orthogonal execution flags shared across `tv quant` subcommands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantCliFlags {
    pub allow_requantize: bool,
    pub allow_lossy_export: bool,
    pub fallback: FallbackPolicy,
    pub offline: bool,
    pub dry_run: bool,
    pub json: bool,
}

impl Default for QuantCliFlags {
    fn default() -> Self {
        Self {
            allow_requantize: false,
            allow_lossy_export: false,
            fallback: FallbackPolicy::Deny,
            offline: false,
            dry_run: false,
            json: true,
        }
    }
}

impl QuantCliFlags {
    #[must_use]
    pub const fn to_sdk_flags(self) -> QuantSdkFlags {
        QuantSdkFlags {
            allow_requantize: self.allow_requantize,
            allow_lossy_export: self.allow_lossy_export,
            fallback: self.fallback,
            offline: self.offline,
            dry_run: self.dry_run,
        }
    }
}

/// Dispatches `tv quant <subcommand> ...` using a fresh [`QuantSdkService`].
pub fn execute_tv_quant(args: &[String]) -> CoreResult<String> {
    let service = QuantSdkService::new();
    execute_tv_quant_with_service(args, &service)
}

/// Dispatches `tv quant <subcommand> ...` backed by a caller-provided [`QuantSdkService`].
pub fn execute_tv_quant_with_service(
    args: &[String],
    service: &QuantSdkService,
) -> CoreResult<String> {
    let sub = args.get(2).map_or("help", String::as_str);
    let tail = args.get(3..).unwrap_or(&[]);
    let flags = parse_quant_cli_flags(tail)?;

    match sub {
        "inspect" => run_inspect(tail, flags, service),
        "decompose" => ds41::run_decompose(tail, flags),
        "inventory" => ds41::run_inventory(tail, flags),
        "extract" => ds41::run_extract(tail, flags),
        "edit" => ds41::run_edit(tail, flags),
        "compose" => ds41::run_compose(tail, flags),
        "calibrate" => ops::run_calibrate(tail, flags),
        "plan" => ops::run_plan(tail, flags),
        "build" => ops::run_build(tail, flags, service),
        "materialize" => ops::run_materialize(tail, flags, service),
        "import" => lifecycle::run_import(tail, flags, service),
        "compile" => lifecycle::run_compile(tail, flags, service),
        "verify" => run_verify(tail, flags, service),
        "bench" => migrate_bench::run_bench(tail, flags, service),
        "migrate" => migrate_bench::run_migrate(tail, flags),
        "diff" => run_diff(tail, flags, service),
        "stage" => lifecycle::run_stage(tail, flags, service),
        "activate" => lifecycle::run_activate(tail, flags, service),
        "rollback" => lifecycle::run_rollback(tail, flags, service),
        "recover" => run_recover(tail, flags),
        "help" | "--help" | "-h" => Ok(quant_help_text().to_string()),
        _ => Err(CoreError::Config(
            "unknown `tv quant` subcommand; run `tv quant --help`",
        )),
    }
}

#[must_use]
pub const fn quant_help_text() -> &'static str {
    "tv quant -- subcommands: inspect | decompose | inventory | extract | edit | compose | calibrate | plan | build | materialize | import | compile | verify | bench | migrate | diff | stage | activate | rollback | recover [--offline] [--dry-run] [--json] [--allow-requantize] [--allow-lossy-export] [--fallback deny|tile|host]"
}

pub(crate) fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(v) = args[i].strip_prefix(&eq) {
            return Some(v);
        }
    }
    None
}

pub(crate) fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub(crate) fn parse_quant_cli_flags(args: &[String]) -> CoreResult<QuantCliFlags> {
    let mut flags = QuantCliFlags::default();
    if has_flag(args, "--allow-requantize") {
        flags.allow_requantize = true;
    }
    if has_flag(args, "--allow-lossy-export") {
        flags.allow_lossy_export = true;
    }
    if has_flag(args, "--offline") {
        flags.offline = true;
    }
    if has_flag(args, "--dry-run") {
        flags.dry_run = true;
    }
    if has_flag(args, "--json") {
        flags.json = true;
    }
    if let Some(raw_fb) = flag_val(args, "--fallback") {
        flags.fallback = parse_cli_fallback_policy(raw_fb)?;
    } else if args.iter().any(|a| a == "--fallback") {
        return Err(CoreError::Config(
            "expected deny|tile|host after --fallback",
        ));
    }
    Ok(flags)
}

pub(crate) fn parse_cli_fallback_policy(raw: &str) -> CoreResult<FallbackPolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "deny" => Ok(FallbackPolicy::Deny),
        "tile" | "allow_device_tile" | "device_tile" => Ok(FallbackPolicy::AllowDeviceTile),
        "host" | "allow_host" => Ok(FallbackPolicy::AllowHost),
        other => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "tv quant --fallback",
            format!("unknown fallback policy `{other}` (expected deny|tile|host)"),
        )),
    }
}

/// Hard network URI ban enforced whenever `--offline` is active (or any remote URI is passed to a
/// local-only quantization operation).
pub(crate) fn reject_remote_uri(raw: &str, offline: bool, context: &str) -> CoreResult<()> {
    let lower = raw.trim().to_ascii_lowercase();
    let is_remote = lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("hf://")
        || lower.starts_with("s3://")
        || lower.starts_with("gs://")
        || lower.starts_with("ftp://")
        || lower.starts_with("ssh://")
        || lower.starts_with("git://");
    if is_remote {
        let msg = if offline {
            format!("remote URI rejected while --offline is active in `{context}`")
        } else {
            format!("remote URI is not permitted by offline local `{context}`")
        };
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            context,
            msg,
        ));
    }
    Ok(())
}

/// Returns `true` if the split name contains `"sealed"`, `"holdout"`, `"test"`, or `"blind"`.
#[must_use]
pub fn is_forbidden_selection_split(split_name: &str) -> bool {
    let lower = split_name.trim().to_ascii_lowercase();
    lower.contains("sealed")
        || lower.contains("holdout")
        || lower.contains("test")
        || lower.contains("blind")
}

/// Serializes any `Serialize` value into deterministic canonical JSON with lexicographically
/// sorted object keys (bit-identical to `QuantSdkService`).
pub(crate) fn canonical_json_string<T: Serialize>(value: &T) -> CoreResult<String> {
    let raw = serde_json::to_value(value).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli::canonical_json_string",
            format!("failed serializing canonical JSON: {err}"),
        )
    })?;
    let sorted = sort_json_value(raw);
    serde_json::to_string(&sorted).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_cli::canonical_json_string",
            format!("failed encoding canonical JSON: {err}"),
        )
    })
}

pub(crate) fn sort_json_value(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut ordered: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, val) in map {
                ordered.insert(k, sort_json_value(val));
            }
            let mut out = serde_json::Map::new();
            for (k, val) in ordered {
                out.insert(k, val);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sort_json_value).collect())
        }
        other => other,
    }
}

pub(crate) fn write_out_if_not_dry_run(
    out_path: Option<&str>,
    inputs: &[&Path],
    content: &str,
    dry_run: bool,
) -> CoreResult<()> {
    if dry_run {
        return Ok(());
    }
    let Some(p) = out_path else {
        return Ok(());
    };
    let mut guard = OutputAliasGuard::new();
    for inp in inputs {
        if inp.exists() {
            guard.add_input_path(inp)?;
        }
    }
    guard.guard_output_file(Path::new(p))?;
    write_bytes_synced(Path::new(p), content.as_bytes())
}

pub(crate) fn parse_u64_flag(args: &[String], flag: &str) -> CoreResult<Option<u64>> {
    match flag_val(args, flag) {
        Some(raw) => raw
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| CoreError::Config("invalid integer value for numeric quant flag")),
        None => Ok(None),
    }
}

pub(crate) fn parse_usize_flag(args: &[String], flag: &str) -> CoreResult<Option<usize>> {
    match flag_val(args, flag) {
        Some(raw) => raw
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| CoreError::Config("invalid integer value for numeric quant flag")),
        None => Ok(None),
    }
}

fn run_inspect(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let source = flag_val(args, "--source")
        .or_else(|| flag_val(args, "--package"))
        .ok_or(CoreError::Config(
            "tv quant inspect requires --source <path>",
        ))?;
    reject_remote_uri(source, flags.offline, "tv quant inspect")?;
    let src_path = Path::new(source);
    let out = flag_val(args, "--out");

    // Inspect persisted DS4.1 workspace cleanly when workspace.json is present.
    if src_path.is_dir() && src_path.join(ds41::WORKSPACE_FILE_NAME).is_file() {
        let json = ds41::inspect_workspace_json(src_path)?;
        write_out_if_not_dry_run(out, &[src_path], &json, flags.dry_run)?;
        return Ok(json);
    }

    let inspection = service.inspect_package(src_path)?;
    let json = inspection.to_canonical_json()?;
    write_out_if_not_dry_run(out, &[src_path], &json, flags.dry_run)?;
    Ok(json)
}

#[derive(Serialize)]
struct VerifyReportDoc {
    schema: String,
    status: String,
    dry_run: bool,
    offline: bool,
    persisted: bool,
    package_format: String,
    model_family: String,
    root_digest: Digest,
    binding_id: Digest,
    graph_ref: Digest,
    index_root_sha256: Digest,
    shard_count: usize,
    engram_table_count: usize,
    total_shard_bytes: u64,
    merkle_4m_verified: bool,
    engram_small_page_verified: bool,
    has_parent_dependency: bool,
    reference_compared: bool,
    reference_identical: Option<bool>,
    reference_logical_equal: Option<bool>,
    sdk_canonical_digest: Digest,
    canonical_digest: Digest,
}

fn run_verify(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let pkg = flag_val(args, "--package")
        .or_else(|| flag_val(args, "--source"))
        .ok_or(CoreError::Config(
            "tv quant verify requires --package <dir>",
        ))?;
    reject_remote_uri(pkg, flags.offline, "tv quant verify")?;
    let reference = flag_val(args, "--reference");
    if let Some(ref_str) = reference {
        reject_remote_uri(ref_str, flags.offline, "tv quant verify --reference")?;
    }
    let report_path = flag_val(args, "--report").or_else(|| flag_val(args, "--out"));

    let pkg_path = Path::new(pkg);
    let inspected = service.inspect_package(pkg_path)?;

    let (merkle_4m_verified, engram_small_page_verified) =
        if pkg_path.is_dir() && pkg_path.join(MANIFEST_REL_PATH).is_file() {
            let caps = default_tvqpack_capabilities();
            let trusted = BTreeMap::new();
            let handle = VerifiedPackageHandle::open_and_verify(pkg_path, &caps, &trusted, false)?;
            handle.verify_all_shards_full(None)?;
            (true, !handle.manifest().engram_page_tables.is_empty())
        } else {
            (false, false)
        };

    let mut reference_compared = false;
    let mut reference_identical = None;
    let mut reference_logical_equal = None;
    let mut input_paths = vec![pkg_path];

    if let Some(ref_str) = reference {
        let ref_path = Path::new(ref_str);
        input_paths.push(ref_path);
        reference_compared = true;
        if ref_path.is_dir() && ref_path.join(MANIFEST_REL_PATH).is_file() {
            let diff = service.diff_packages(ref_path, pkg_path)?;
            reference_identical = Some(diff.identical);
            let logical = compare_logical_artifacts(ref_path, pkg_path)?;
            reference_logical_equal = Some(logical.logical_equal);
            if has_flag(args, "--require-equal") && !logical.logical_equal {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "tv quant verify",
                    "package does not logically match --reference under --require-equal",
                ));
            }
        } else if pkg_path.is_dir()
            && pkg_path.join(MANIFEST_REL_PATH).is_file()
            && ref_path.is_dir()
            && dir_has_safetensors_files(ref_path)
        {
            // Real per-tensor & Engram byte-content comparison independent of directory name (`Q03`).
            let logical = compare_tvqpack_against_hf_reference(ref_path, pkg_path)?;
            reference_identical = Some(false);
            reference_logical_equal = Some(logical.logical_equal);
            if has_flag(args, "--require-equal") && !logical.logical_equal {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "tv quant verify",
                    format!(
                        "cross-format tensor comparison failed under --require-equal (added={}, removed={}, modified={}, engram_diff={})",
                        logical.added_logical_keys.len(),
                        logical.removed_logical_keys.len(),
                        logical.modified_logical_keys.len(),
                        logical.modified_engram_layers.len()
                    ),
                ));
            }
        } else {
            // No real tensor-level comparator exists for this cross-format pair: fail closed (`Q03`).
            reference_identical = Some(false);
            reference_logical_equal = None;
            if has_flag(args, "--require-equal") {
                return Err(CoreError::Unsupported(
                    "cross-format --require-equal has no verified per-tensor comparator for this --reference format",
                ));
            }
        }
    }

    let status = if flags.dry_run {
        "DRY_RUN_ONLY".to_string()
    } else {
        "PASS".to_string()
    };

    let canonical_digest = canonical_cli_parity_digest(
        "quant_verify",
        &[
            ("binding_id", &inspected.binding_id.to_hex()),
            ("dry_run", if flags.dry_run { "true" } else { "false" }),
            ("index_root", &inspected.index_root_sha256.to_hex()),
            ("root_digest", &inspected.root_digest.to_hex()),
            ("status", &status),
        ],
    );

    let report = VerifyReportDoc {
        schema: TV_QUANT_CLI_SCHEMA_V1.to_string(),
        status,
        dry_run: flags.dry_run,
        offline: flags.offline,
        persisted: !flags.dry_run && report_path.is_some(),
        package_format: inspected.format,
        model_family: inspected.model_family,
        root_digest: inspected.root_digest,
        binding_id: inspected.binding_id,
        graph_ref: inspected.graph_ref,
        index_root_sha256: inspected.index_root_sha256,
        shard_count: inspected.shards.len(),
        engram_table_count: inspected.engram_tables.len(),
        total_shard_bytes: inspected.total_shard_bytes,
        merkle_4m_verified,
        engram_small_page_verified,
        has_parent_dependency: inspected.has_parent_dependency,
        reference_compared,
        reference_identical,
        reference_logical_equal,
        sdk_canonical_digest: inspected.canonical_digest,
        canonical_digest,
    };

    let json = canonical_json_string(&report)?;
    write_out_if_not_dry_run(report_path, &input_paths, &json, flags.dry_run)?;
    Ok(json)
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct LogicalDiffSummary {
    pub(crate) logical_equal: bool,
    pub(crate) added_logical_keys: Vec<String>,
    pub(crate) removed_logical_keys: Vec<String>,
    pub(crate) modified_logical_keys: Vec<String>,
    pub(crate) modified_engram_layers: Vec<u32>,
}

/// Compares logical weights/segments & Engram table contents independent of physical shard
/// ordering (`SegmentRole::SlotLayout` is ignored as purely physical layout metadata).
pub(crate) fn compare_logical_artifacts(
    left: &Path,
    right: &Path,
) -> CoreResult<LogicalDiffSummary> {
    if left.is_dir()
        && right.is_dir()
        && left.join(ds41::WORKSPACE_FILE_NAME).is_file()
        && right.join(ds41::WORKSPACE_FILE_NAME).is_file()
    {
        return ds41::compare_workspaces_logical(left, right);
    }

    let caps = default_tvqpack_capabilities();
    let trusted = BTreeMap::new();
    let lhs = VerifiedPackageHandle::open_and_verify(left, &caps, &trusted, false)?;
    let rhs = VerifiedPackageHandle::open_and_verify(right, &caps, &trusted, false)?;
    lhs.verify_all_shards_full(None)?;
    rhs.verify_all_shards_full(None)?;

    let lhs_map = extract_logical_segment_digests(&lhs);
    let rhs_map = extract_logical_segment_digests(&rhs);

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();

    for (key, rhs_dig) in &rhs_map {
        match lhs_map.get(key) {
            None => added.push(key.clone()),
            Some(lhs_dig) if lhs_dig != rhs_dig => modified.push(key.clone()),
            Some(_) => {}
        }
    }
    for key in lhs_map.keys() {
        if !rhs_map.contains_key(key) {
            removed.push(key.clone());
        }
    }

    let mut modified_engram = Vec::new();
    let lhs_eng: BTreeMap<u32, (u64, u64, Digest)> = lhs
        .manifest()
        .engram_page_tables
        .iter()
        .map(|e| (e.layer_id, (e.row_count, e.page_bytes, e.small_page_root)))
        .collect();
    let rhs_eng: BTreeMap<u32, (u64, u64, Digest)> = rhs
        .manifest()
        .engram_page_tables
        .iter()
        .map(|e| (e.layer_id, (e.row_count, e.page_bytes, e.small_page_root)))
        .collect();
    let all_eng_layers: BTreeSet<u32> = lhs_eng.keys().chain(rhs_eng.keys()).copied().collect();
    for lid in all_eng_layers {
        match (lhs_eng.get(&lid), rhs_eng.get(&lid)) {
            (Some(&(l_rows, l_pg, l_root)), Some(&(r_rows, r_pg, r_root)))
                if l_rows == r_rows && l_pg == r_pg && l_root == r_root =>
            {
                // Identical row count, page geometry, and Merkle small_page_root => cryptographically equal in O(1).
            }
            (Some(&(l_rows, _, _)), Some(&(r_rows, _, _))) if l_rows == r_rows => {
                // Different page geometry (e.g. 4 KiB vs 16 KiB) or root: verify row-by-row in bounded 64-row batches.
                let mut layer_differs = false;
                let mut start = 0_u64;
                while start < l_rows {
                    let end = (start + 64).min(l_rows);
                    let batch: Vec<u64> = (start..end).collect();
                    let lg = lhs.gather_verified_engram_rows(lid, &batch)?;
                    let rg = rhs.gather_verified_engram_rows(lid, &batch)?;
                    let expected_len = ((end - start) * ENGRAM_ROW_BYTES) as usize;
                    if lg.rows.len() != expected_len
                        || rg.rows.len() != expected_len
                        || lg.rows != rg.rows
                    {
                        layer_differs = true;
                        break;
                    }
                    start = end;
                }
                if layer_differs {
                    modified_engram.push(lid);
                }
            }
            _ => modified_engram.push(lid),
        }
    }

    let logical_equal =
        added.is_empty() && removed.is_empty() && modified.is_empty() && modified_engram.is_empty();
    Ok(LogicalDiffSummary {
        logical_equal,
        added_logical_keys: added,
        removed_logical_keys: removed,
        modified_logical_keys: modified,
        modified_engram_layers: modified_engram,
    })
}

fn dir_has_safetensors_files(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        if ent
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            return true;
        }
    }
    false
}

fn stream_hash_file_slice(path: &Path, offset: u64, byte_len: u64) -> CoreResult<Digest> {
    let mut f = File::open(path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut rem = byte_len;
    let mut buf = [0_u8; 64 * 1024];
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..take]).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "compare_tvqpack_against_hf_reference",
                format!("short read `{}`: {err}", path.display()),
            )
        })?;
        hasher.update(&buf[..take]);
        rem -= take as u64;
    }
    let out: [u8; 32] = hasher.finalize().into();
    Ok(Digest(out))
}

fn read_slice_exact_q03(path: &Path, offset: u64, byte_len: usize) -> CoreResult<Vec<u8>> {
    let mut f = File::open(path)
        .map_err(|err| CoreError::IoError(format!("open `{}`: {err}", path.display())))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|err| CoreError::IoError(format!("seek `{}`: {err}", path.display())))?;
    let mut buf = vec![0_u8; byte_len];
    f.read_exact(&mut buf).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "compare_tvqpack_against_hf_reference",
            format!("short read `{}`: {err}", path.display()),
        )
    })?;
    Ok(buf)
}

/// Real per-tensor cross-format comparator verifying canonical tensor names, shapes, wire dtypes,
/// exact byte digests, and Engram table rows between an HF SafeTensors reference directory and a
/// sealed `TVQPACK` directory, completely independent of directory names (`Q03`).
pub(crate) fn compare_tvqpack_against_hf_reference(
    ref_hf_dir: &Path,
    pkg_dir: &Path,
) -> CoreResult<LogicalDiffSummary> {
    let caps = default_tvqpack_capabilities();
    let trusted = BTreeMap::new();
    let mut handle = VerifiedPackageHandle::open_and_verify(pkg_dir, &caps, &trusted, false)?;
    handle.verify_all_shards_full(None)?;

    let cat_rec = handle
        .qidx()
        .records()
        .iter()
        .find(|r| r.param_key_id == TVQPACK_TENSOR_CATALOG_KEY)
        .ok_or(CoreError::Unsupported(
            "TVQPACK missing tensor catalog required for cross-format --require-equal verification",
        ))?;
    let cat_key = SegmentKey::new(
        cat_rec.param_key_id.clone(),
        cat_rec.variant_id,
        cat_rec.role,
        cat_rec.stage,
        cat_rec.part,
    );
    let cat_bytes = handle.read_verified_segment(&cat_key, None)?;
    let catalog: TvqTensorCatalog = serde_json::from_slice(&cat_bytes).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "compare_tvqpack_against_hf_reference",
            format!("invalid TVQPACK tensor catalog: {e}"),
        )
    })?;

    let mut pkg_qidx_by_key: BTreeMap<&str, (Digest, u64)> = BTreeMap::new();
    for rec in handle.qidx().records() {
        if matches!(rec.role, SegmentRole::Codes | SegmentRole::Scales) {
            pkg_qidx_by_key.insert(
                rec.param_key_id.as_str(),
                (rec.content_sha256, rec.payload_bytes),
            );
        }
    }
    let mut pkg_catalog_map: BTreeMap<&str, _> = BTreeMap::new();
    for entry in &catalog.entries {
        pkg_catalog_map.insert(entry.canonical_name.as_str(), entry);
    }

    let scan = scan_safetensors_dir_streaming(ref_hf_dir)?;
    if scan.indexed_tensors.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "compare_tvqpack_against_hf_reference",
            "HF reference directory contains no SafeTensors tensors",
        ));
    }

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    let mut seen_ref_names: BTreeSet<&str> = BTreeSet::new();

    let engram_pair_layers: BTreeSet<u32> = scan
        .discovered_engram_pairs
        .iter()
        .map(|p| p.layer_id)
        .collect();
    for t in &scan.indexed_tensors {
        if (t.canonical_name.ends_with(".engram.embed.weight")
            || t.canonical_name.ends_with(".engram.embed.scale"))
            && let Some(lid) = t
                .canonical_name
                .strip_prefix("layers.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<u32>().ok())
            && engram_pair_layers.contains(&lid)
        {
            continue;
        }
        seen_ref_names.insert(t.canonical_name.as_str());
        let Some(pkg_entry) = pkg_catalog_map.get(t.canonical_name.as_str()) else {
            removed.push(t.canonical_name.clone());
            continue;
        };
        if pkg_entry.is_requantized
            || pkg_entry.shape != t.shape
            || pkg_entry.wire_dtype != t.wire_dtype
        {
            modified.push(t.canonical_name.clone());
            continue;
        }
        let Some(&(pkg_sha, pkg_len)) = pkg_qidx_by_key.get(pkg_entry.param_key_id.as_str()) else {
            modified.push(t.canonical_name.clone());
            continue;
        };
        if pkg_len != t.byte_len {
            modified.push(t.canonical_name.clone());
            continue;
        }
        let shard_abs = ref_hf_dir.join(&t.shard_rel_path);
        let ref_sha = stream_hash_file_slice(&shard_abs, t.file_offset, t.byte_len)?;
        if ref_sha != pkg_sha {
            modified.push(t.canonical_name.clone());
        }
    }
    for name in pkg_catalog_map.keys() {
        if !seen_ref_names.contains(name) {
            added.push((*name).to_string());
        }
    }

    // Compare Engram tables row-by-row (weight + scale bytes) when present.
    let mut modified_engram = Vec::new();
    let pkg_eng: BTreeMap<u32, u64> = handle
        .manifest()
        .engram_page_tables
        .iter()
        .map(|e| (e.layer_id, e.row_count))
        .collect();
    let mut seen_eng_layers = BTreeSet::new();
    for pair in &scan.discovered_engram_pairs {
        seen_eng_layers.insert(pair.layer_id);
        match pkg_eng.get(&pair.layer_id) {
            Some(&pkg_rows) if pkg_rows == pair.row_count => {
                let mut start = 0_u64;
                let mut differs = false;
                while start < pair.row_count {
                    let end = (start + 64).min(pair.row_count);
                    let batch: Vec<u64> = (start..end).collect();
                    let gathered = handle.gather_verified_engram_rows(pair.layer_id, &batch)?;
                    let cnt = (end - start) as usize;
                    let w_bytes = read_slice_exact_q03(
                        &pair.weight_file,
                        pair.weight_offset + start * ENGRAM_WEIGHT_ROW_BYTES,
                        cnt * (ENGRAM_WEIGHT_ROW_BYTES as usize),
                    )?;
                    let s_bytes = read_slice_exact_q03(
                        &pair.scale_file,
                        pair.scale_offset + start * ENGRAM_SCALE_ROW_BYTES,
                        cnt * (ENGRAM_SCALE_ROW_BYTES as usize),
                    )?;
                    let mut ref_interleaved = Vec::with_capacity(cnt * (ENGRAM_ROW_BYTES as usize));
                    for r in 0..cnt {
                        let w0 = r * (ENGRAM_WEIGHT_ROW_BYTES as usize);
                        let s0 = r * (ENGRAM_SCALE_ROW_BYTES as usize);
                        ref_interleaved.extend_from_slice(
                            &w_bytes[w0..w0 + (ENGRAM_WEIGHT_ROW_BYTES as usize)],
                        );
                        ref_interleaved.extend_from_slice(
                            &s_bytes[s0..s0 + (ENGRAM_SCALE_ROW_BYTES as usize)],
                        );
                    }
                    if gathered.rows != ref_interleaved {
                        differs = true;
                        break;
                    }
                    start = end;
                }
                if differs {
                    modified_engram.push(pair.layer_id);
                }
            }
            _ => modified_engram.push(pair.layer_id),
        }
    }
    for &lid in pkg_eng.keys() {
        if !seen_eng_layers.contains(&lid) {
            modified_engram.push(lid);
        }
    }

    let logical_equal =
        added.is_empty() && removed.is_empty() && modified.is_empty() && modified_engram.is_empty();
    Ok(LogicalDiffSummary {
        logical_equal,
        added_logical_keys: added,
        removed_logical_keys: removed,
        modified_logical_keys: modified,
        modified_engram_layers: modified_engram,
    })
}

fn extract_logical_segment_digests(handle: &VerifiedPackageHandle) -> BTreeMap<String, Digest> {
    let mut map = BTreeMap::new();
    for rec in handle.qidx().records() {
        if rec.role == SegmentRole::SlotLayout {
            // Physical slot layout reordering does not change logical weights.
            continue;
        }
        let logical_key = format!(
            "{}:role={}:stage={}:part={}",
            rec.param_key_id,
            rec.role.canonical_tag(),
            rec.stage,
            rec.part
        );
        map.insert(logical_key, rec.content_sha256);
    }
    map
}

#[derive(Serialize)]
struct LogicalDiffOutput {
    schema: String,
    lhs_root_digest: Digest,
    rhs_root_digest: Digest,
    identical: bool,
    logical_mode: bool,
    logical_equal: bool,
    added_logical_keys: Vec<String>,
    removed_logical_keys: Vec<String>,
    modified_logical_keys: Vec<String>,
    modified_engram_layers: Vec<u32>,
    byte_delta: i64,
    sdk_canonical_digest: Digest,
    canonical_digest: Digest,
}

fn run_diff(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let left = flag_val(args, "--left")
        .ok_or(CoreError::Config("tv quant diff requires --left <path>"))?;
    let right = flag_val(args, "--right")
        .ok_or(CoreError::Config("tv quant diff requires --right <path>"))?;
    reject_remote_uri(left, flags.offline, "tv quant diff --left")?;
    reject_remote_uri(right, flags.offline, "tv quant diff --right")?;

    let logical_mode = has_flag(args, "--logical");
    let require_equal = has_flag(args, "--require-equal");
    let out = flag_val(args, "--out");
    let left_path = Path::new(left);
    let right_path = Path::new(right);

    if !logical_mode {
        let diff = service.diff_packages(left_path, right_path)?;
        if require_equal && !diff.identical {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "tv quant diff",
                "packages differ under --require-equal",
            ));
        }
        let json = diff.to_canonical_json()?;
        write_out_if_not_dry_run(out, &[left_path, right_path], &json, flags.dry_run)?;
        return Ok(json);
    }

    // Q08: Dispatch workspace-vs-workspace `--logical` comparison BEFORE `service.diff_packages`
    // so two valid `decompose` workspaces compare cleanly instead of failing as non-TVQPACK dirs.
    let both_workspaces = left_path.is_dir()
        && right_path.is_dir()
        && left_path.join(ds41::WORKSPACE_FILE_NAME).is_file()
        && right_path.join(ds41::WORKSPACE_FILE_NAME).is_file();

    let logical = compare_logical_artifacts(left_path, right_path)?;
    if require_equal && !logical.logical_equal {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "tv quant diff --logical",
            format!(
                "logical mismatch under --require-equal (added={}, removed={}, modified={}, engram_diff={})",
                logical.added_logical_keys.len(),
                logical.removed_logical_keys.len(),
                logical.modified_logical_keys.len(),
                logical.modified_engram_layers.len()
            ),
        ));
    }

    let (lhs_root_digest, rhs_root_digest, identical, byte_delta, sdk_canonical_digest) =
        if both_workspaces {
            let lhs_ws_bytes = fs::read(left_path.join(ds41::WORKSPACE_FILE_NAME))
                .map_err(|e| CoreError::IoError(format!("read left workspace.json: {e}")))?;
            let rhs_ws_bytes = fs::read(right_path.join(ds41::WORKSPACE_FILE_NAME))
                .map_err(|e| CoreError::IoError(format!("read right workspace.json: {e}")))?;
            let lhs_dig = Digest::hash_domain("ds41_workspace_diff", &lhs_ws_bytes);
            let rhs_dig = Digest::hash_domain("ds41_workspace_diff", &rhs_ws_bytes);
            let can = canonical_cli_parity_digest(
                "quant_diff_workspace_logical",
                &[
                    ("lhs", &lhs_dig.to_hex()),
                    ("rhs", &rhs_dig.to_hex()),
                    (
                        "logical_equal",
                        if logical.logical_equal {
                            "true"
                        } else {
                            "false"
                        },
                    ),
                ],
            );
            (
                lhs_dig,
                rhs_dig,
                lhs_dig == rhs_dig,
                (rhs_ws_bytes.len() as i64) - (lhs_ws_bytes.len() as i64),
                can,
            )
        } else {
            let diff = service.diff_packages(left_path, right_path)?;
            (
                diff.lhs_root_digest,
                diff.rhs_root_digest,
                diff.identical,
                diff.byte_delta,
                diff.canonical_digest,
            )
        };

    let out_doc = LogicalDiffOutput {
        schema: TV_QUANT_CLI_SCHEMA_V1.to_string(),
        lhs_root_digest,
        rhs_root_digest,
        identical,
        logical_mode: true,
        logical_equal: logical.logical_equal,
        added_logical_keys: logical.added_logical_keys,
        removed_logical_keys: logical.removed_logical_keys,
        modified_logical_keys: logical.modified_logical_keys,
        modified_engram_layers: logical.modified_engram_layers,
        byte_delta,
        sdk_canonical_digest,
        canonical_digest: sdk_canonical_digest,
    };
    let json = canonical_json_string(&out_doc)?;
    write_out_if_not_dry_run(out, &[left_path, right_path], &json, flags.dry_run)?;
    Ok(json)
}

#[derive(Serialize)]
struct RecoverAliasOutput {
    schema: String,
    compat_alias: bool,
    target_binary: String,
    target_subcommand: String,
    recommended_command: String,
    gguf_direct_training_supported: bool,
    dry_run: bool,
    offline: bool,
    status: String,
}

fn run_recover(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let source = flag_val(args, "--source")
        .or_else(|| flag_val(args, "--package"))
        .or_else(|| flag_val(args, "--workspace"));
    if let Some(src) = source {
        reject_remote_uri(src, flags.offline, "tv quant recover")?;
        let lower = src.trim().to_ascii_lowercase();
        let is_gguf_target = lower.ends_with(".gguf") || dir_has_gguf_extension(Path::new(src));
        if is_gguf_target {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "tv quant recover",
                "direct recovery/LoRA/SFT training on GGUF is unsupported; supply HF SafeTensors or TVQPACK recovery workspace to `tv-train quant-recover`",
            ));
        }
    }
    let out = flag_val(args, "--out");
    let doc = RecoverAliasOutput {
        schema: TV_QUANT_CLI_SCHEMA_V1.to_string(),
        compat_alias: true,
        target_binary: "tv-train".to_string(),
        target_subcommand: "quant-recover".to_string(),
        recommended_command:
            "tv-train quant-recover --base-model <hf-or-tvqpack> --base-source signed-tvqpack --eval-split dev_select --out <dir>"
                .to_string(),
        gguf_direct_training_supported: false,
        dry_run: flags.dry_run,
        offline: flags.offline,
        status: if flags.dry_run {
            "DRY_RUN_ONLY".to_string()
        } else {
            "REDIRECT_TO_TV_TRAIN".to_string()
        },
    };
    let json = canonical_json_string(&doc)?;
    let inputs: Vec<&Path> = source.into_iter().map(Path::new).collect();
    write_out_if_not_dry_run(out, &inputs, &json, flags.dry_run)?;
    Ok(json)
}

fn dir_has_gguf_extension(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return false;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return true;
        }
    }
    false
}

/// Audits a source file buffer against `Q49` hygiene contracts: line count ceiling (`<= max_lines`)
/// and strictly LF-only line endings (zero `\r\n` CRLF).
pub fn audit_source_hygiene(source_name: &str, content: &str, max_lines: usize) -> CoreResult<()> {
    if content.as_bytes().contains(&b'\r') {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "audit_source_hygiene",
            format!(
                "source file `{source_name}` contains forbidden CRLF/CR bytes (must be LF-only)"
            ),
        ));
    }
    let line_count = content.lines().count();
    if line_count > max_lines {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "audit_source_hygiene",
            format!(
                "source file `{source_name}` has {line_count} lines, exceeding ceiling {max_lines}"
            ),
        ));
    }
    Ok(())
}

/// Audits `docs/CAPABILITIES.json` (`Q52`):
/// 1. Preserves `train_lora_or_sft_direct_on_gguf` strictly at `verified_level == "unsupported"`.
/// 2. Rejects any quantization entry claiming `hardware_measured` without a matching validated
///    `PASS` + `HardwareMeasured` [`QuantVerifyReceipt`].
pub fn audit_capabilities_against_receipts(
    capabilities_json: &str,
    receipts: &[QuantVerifyReceipt],
) -> CoreResult<()> {
    let doc: serde_json::Value = serde_json::from_str(capabilities_json).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "audit_capabilities_against_receipts",
            format!("invalid CAPABILITIES.json: {err}"),
        )
    })?;
    let schema = doc
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if schema != "tv-capabilities-v1" {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "audit_capabilities_against_receipts",
            format!("unsupported CAPABILITIES schema `{schema}`"),
        ));
    }
    let entries = doc
        .get("entries")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "audit_capabilities_against_receipts",
                "CAPABILITIES.json missing `entries` array",
            )
        })?;

    for r in receipts {
        r.validate()?;
    }

    let mut found_gguf_train_guard = false;
    for entry in entries {
        let op = entry
            .get("operation")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let level = entry
            .get("verified_level")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let kind = entry
            .get("artifact_kind")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");

        if op == "train_lora_or_sft_direct_on_gguf" {
            found_gguf_train_guard = true;
            if level != "unsupported" || kind != "unsupported" {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "audit_capabilities_against_receipts",
                    format!(
                        "CAPABILITIES.json must preserve train_lora_or_sft_direct_on_gguf as unsupported (got verified_level=`{level}`, artifact_kind=`{kind}`)"
                    ),
                ));
            }
        }

        let is_quant_entry = op.starts_with("quant_")
            || entry
                .get("loadable_by")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .any(|s| s.starts_with("tv quant"))
                });

        if is_quant_entry && level == "hardware_measured" {
            let has_matching_pass = receipts.iter().any(|r| {
                r.status == ReceiptStatus::Pass
                    && r.evidence_level == EvidenceLevel::HardwareMeasured
                    && !r.hardware.is_software_rasterizer
                    && r.hardware.queue_completions >= 1
            });
            if !has_matching_pass {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "audit_capabilities_against_receipts",
                    format!(
                        "fabricated hardware_measured claim for `{op}` without matching validated PASS hardware_measured quant/v1 receipt"
                    ),
                ));
            }
        }
    }

    if !found_gguf_train_guard {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "audit_capabilities_against_receipts",
            "CAPABILITIES.json missing mandatory train_lora_or_sft_direct_on_gguf=unsupported guard entry",
        ));
    }
    Ok(())
}
