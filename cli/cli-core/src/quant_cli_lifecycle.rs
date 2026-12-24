//! Package import, hardware-matched device compilation, and CAS hot-swap lifecycle commands
//! (`import`, `compile`, `stage`, `activate`, `rollback`) backed directly by [`QuantSdkService`]
//! (`Q42`, `Q78`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::quant_pipeline_bridge::probe_local_host_device_name;
use tensvode_engine_sdk::{
    ActivateArtifactRequest, BadPageCircuitBreakerConfig, CompiledDevicePlan, DeviceTargetProfile,
    ImportMode, QuantSdkService, RollbackArtifactRequest, StageArtifactRequest,
};
use tensvode_quant_pack::Digest;

use crate::component_safety::write_bytes_synced;
use crate::quant_cli::{
    QuantCliFlags, TV_QUANT_CLI_SCHEMA_V1, canonical_json_string, flag_val, has_flag,
    parse_u64_flag, reject_remote_uri, write_out_if_not_dry_run,
};

const LIFECYCLE_STATE_SCHEMA_V1: &str = "tv-quant-lifecycle-state/v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedLifecycleDomain {
    isolation_domain: String,
    active_generation: u64,
    previous_generation: Option<u64>,
    active_artifact_id: String,
    active_plan_id: Digest,
    #[serde(default)]
    previous_artifact_id: Option<String>,
    #[serde(default)]
    previous_plan_id: Option<Digest>,
    staged_artifact_id: Option<String>,
    staged_plan_id: Option<Digest>,
    staged_snapshot_id: Option<Digest>,
    staged_token_id: Option<String>,
    /// Generation that was active when this candidate was staged (`Q07`).
    #[serde(default)]
    staged_base_generation: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedLifecycleStore {
    schema: String,
    domains: BTreeMap<String, PersistedLifecycleDomain>,
}

pub(crate) fn run_import(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let pkg = flag_val(args, "--package")
        .or_else(|| flag_val(args, "--source"))
        .ok_or(CoreError::Config(
            "tv quant import requires --package <dir>",
        ))?;
    let mode_raw = flag_val(args, "--mode").unwrap_or("copy");
    let mode = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "copy" => ImportMode::Copy,
        "reference" => ImportMode::Reference,
        _ => {
            return Err(CoreError::Config(
                "invalid --mode for `tv quant import`; expected `copy` or `reference`",
            ));
        }
    };
    let out_str = match mode {
        ImportMode::Copy => flag_val(args, "--out").ok_or(CoreError::Config(
            "tv quant import --mode copy requires --out <dir>",
        ))?,
        ImportMode::Reference => flag_val(args, "--out").unwrap_or(pkg),
    };

    reject_remote_uri(pkg, flags.offline, "tv quant import --package")?;
    reject_remote_uri(out_str, flags.offline, "tv quant import --out")?;

    let effective_offline = flags.offline || has_flag(args, "--offline");
    let record = service.import_package_with_flags(
        Path::new(pkg),
        mode,
        Path::new(out_str),
        effective_offline,
        flags.to_sdk_flags(),
    )?;
    record.to_canonical_json()
}

pub(crate) fn run_compile(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let pkg = flag_val(args, "--package")
        .or_else(|| flag_val(args, "--source"))
        .ok_or(CoreError::Config(
            "tv quant compile requires --package <dir>",
        ))?;
    let device_arg = flag_val(args, "--device").unwrap_or("cpu");
    let out = flag_val(args, "--out");

    reject_remote_uri(pkg, flags.offline, "tv quant compile --package")?;
    reject_remote_uri(device_arg, flags.offline, "tv quant compile --device")?;
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant compile --out")?;
    }

    let pkg_path = Path::new(pkg);
    let device = resolve_device_profile(device_arg)?;
    let imported = service.import_package_with_flags(
        pkg_path,
        ImportMode::Reference,
        pkg_path,
        flags.offline,
        QuantCliFlags {
            dry_run: false,
            ..flags
        }
        .to_sdk_flags(),
    )?;
    let plan = service.compile_for_device_with_flags(
        &imported.artifact_id,
        &device,
        flags.to_sdk_flags(),
    )?;
    let json = plan.to_canonical_json()?;
    write_out_if_not_dry_run(out, &[pkg_path], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn resolve_device_profile(spec: &str) -> CoreResult<DeviceTargetProfile> {
    let trimmed = spec.trim();
    if trimmed.starts_with('{') {
        let prof: DeviceTargetProfile = serde_json::from_str(trimmed).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "resolve_device_profile",
                format!("invalid inline device profile JSON: {err}"),
            )
        })?;
        prof.validate()?;
        return Ok(prof);
    }
    let path = Path::new(trimmed);
    if path.is_file() {
        let raw = fs::read_to_string(path)
            .map_err(|err| CoreError::IoError(format!("read device profile file: {err}")))?;
        let prof: DeviceTargetProfile = serde_json::from_str(&raw).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "resolve_device_profile",
                format!("invalid device profile JSON file: {err}"),
            )
        })?;
        prof.validate()?;
        return Ok(prof);
    }

    let preset = match trimmed.to_ascii_lowercase().as_str() {
        "auto" | "local" => {
            let brand = probe_local_host_device_name();
            let fp = brand
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '-'
                    }
                })
                .collect::<String>();
            let is_macos_arm = cfg!(all(target_os = "macos", target_arch = "aarch64"));
            DeviceTargetProfile {
                device_fingerprint: format!("host-{fp}"),
                provider: if is_macos_arm { "metal" } else { "cpu" }.to_string(),
                arch_tag: std::env::consts::ARCH.to_string(),
                driver_version: format!("host-{}", std::env::consts::OS),
                alignment_bytes: if is_macos_arm { 16_384 } else { 4096 },
                native_fused_formats: vec![
                    "tv.ds_mxfp4_v1".to_string(),
                    "tv.ds_ih4_swar_v1".to_string(),
                    "tv.ds_pair_v1".to_string(),
                    "tv.sym_int4_v1".to_string(),
                    "ggml.q4_k_v1".to_string(),
                    "tv.ds41.text.v1".to_string(),
                ],
                device_tile_formats: vec!["tv.nvfp4.g16_e4m3_global_v1".to_string()],
                is_simulated: false,
            }
        }
        "cpu" | "host" => DeviceTargetProfile {
            device_fingerprint: format!("cpu-host-{}", std::env::consts::ARCH),
            provider: "cpu".to_string(),
            arch_tag: std::env::consts::ARCH.to_string(),
            driver_version: "host-portable-1.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: vec![
                "tv.ds_mxfp4_v1".to_string(),
                "tv.ds_ih4_swar_v1".to_string(),
                "tv.ds_pair_v1".to_string(),
                "tv.sym_int4_v1".to_string(),
                "ggml.q4_k_v1".to_string(),
            ],
            device_tile_formats: vec!["tv.nvfp4.g16_e4m3_global_v1".to_string()],
            is_simulated: false,
        },
        "metal" | "apple-metal" | "m5-max" | "m4-max" => DeviceTargetProfile {
            device_fingerprint: "apple-m5-max-128g".to_string(),
            provider: "metal".to_string(),
            arch_tag: "applegpu_g17s".to_string(),
            driver_version: "macos-16.0".to_string(),
            alignment_bytes: 16_384,
            native_fused_formats: vec![
                "tv.ds_mxfp4_v1".to_string(),
                "tv.ds_ih4_swar_v1".to_string(),
                "tv.ds_pair_v1".to_string(),
                "tv.sym_int4_v1".to_string(),
                "ggml.q4_k_v1".to_string(),
                "tv.ds41.text.v1".to_string(),
            ],
            device_tile_formats: vec!["tv.nvfp4.g16_e4m3_global_v1".to_string()],
            is_simulated: false,
        },
        "cuda" | "cuda-sm80" | "a100" | "rtx3090" => DeviceTargetProfile {
            device_fingerprint: "nvidia-sm80-cuda".to_string(),
            provider: "cuda".to_string(),
            arch_tag: "sm_80".to_string(),
            driver_version: "cuda-12.6".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: vec![
                "tv.ds_mxfp4_v1".to_string(),
                "tv.sym_int4_v1".to_string(),
                "ggml.q4_k_v1".to_string(),
                "tv.ds41.text.v1".to_string(),
            ],
            device_tile_formats: vec!["tv.ds_ih4_swar_v1".to_string(), "tv.ds_pair_v1".to_string()],
            is_simulated: false,
        },
        "rocm" | "rocm-mi300x" | "mi300x" | "gfx942" => DeviceTargetProfile {
            device_fingerprint: "amd-instinct-mi300x-192g".to_string(),
            provider: "rocm".to_string(),
            arch_tag: "gfx942".to_string(),
            driver_version: "rocm-hip-7.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: rocm_native_fused_formats(),
            device_tile_formats: Vec::new(),
            is_simulated: false,
        },
        "rocm-mi355x" | "mi355x" | "gfx950" => DeviceTargetProfile {
            device_fingerprint: "amd-instinct-mi355x-288g".to_string(),
            provider: "rocm".to_string(),
            arch_tag: "gfx950".to_string(),
            driver_version: "rocm-hip-7.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: rocm_native_fused_formats(),
            device_tile_formats: Vec::new(),
            is_simulated: false,
        },
        "rocm-r9700" | "r9700" | "rocm-gfx1201-32g" => DeviceTargetProfile {
            device_fingerprint: "amd-radeon-ai-pro-r9700-32g".to_string(),
            provider: "rocm".to_string(),
            arch_tag: "gfx1201".to_string(),
            driver_version: "rocm-hip-7.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: rocm_native_fused_formats(),
            device_tile_formats: Vec::new(),
            is_simulated: false,
        },
        "rocm-rx9070xt" | "rx9070xt" | "gfx1201" => DeviceTargetProfile {
            device_fingerprint: "amd-radeon-rx-9070-xt-16g".to_string(),
            provider: "rocm".to_string(),
            arch_tag: "gfx1201".to_string(),
            driver_version: "rocm-hip-7.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: rocm_native_fused_formats(),
            device_tile_formats: Vec::new(),
            is_simulated: false,
        },
        "rocm-strix-halo" | "strix-halo" | "gfx1151" => DeviceTargetProfile {
            device_fingerprint: "amd-strix-halo-gfx1151-uma".to_string(),
            provider: "rocm".to_string(),
            arch_tag: "gfx1151".to_string(),
            driver_version: "rocm-hip-7.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: rocm_native_fused_formats(),
            device_tile_formats: Vec::new(),
            is_simulated: false,
        },
        "tile-only" => DeviceTargetProfile {
            device_fingerprint: "generic-tile-accel".to_string(),
            provider: "vulkan".to_string(),
            arch_tag: "spirv_tile_v1".to_string(),
            driver_version: "vk-1.3".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: Vec::new(),
            device_tile_formats: vec![
                "tv.ds_mxfp4_v1".to_string(),
                "tv.ds_ih4_swar_v1".to_string(),
                "tv.sym_int4_v1".to_string(),
            ],
            is_simulated: false,
        },
        "simulated" | "llvmpipe" | "swiftshader" => DeviceTargetProfile {
            device_fingerprint: "llvmpipe-simulated".to_string(),
            provider: "vulkan".to_string(),
            arch_tag: "llvmpipe".to_string(),
            driver_version: "mesa-sim-0.0".to_string(),
            alignment_bytes: 4096,
            native_fused_formats: Vec::new(),
            device_tile_formats: Vec::new(),
            is_simulated: true,
        },
        other => {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "resolve_device_profile",
                format!(
                    "unknown device target `{other}` (expected cpu|metal|cuda|rocm|mi300x|mi355x|r9700|rx9070xt|strix-halo|tile-only|simulated or profile JSON)"
                ),
            ));
        }
    };
    preset.validate()?;
    Ok(preset)
}

fn rocm_native_fused_formats() -> Vec<String> {
    vec![
        "tv.sym_int4_v1".to_string(),
        "tv.nf4_v1".to_string(),
        "tvq.inkling2.mixed_q4g32_ste_v1".to_string(),
        "tvq.inkling2.mixed_q2g32_ste_v1".to_string(),
    ]
}

pub(crate) fn run_stage(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let pkg = flag_val(args, "--package")
        .or_else(|| flag_val(args, "--source"))
        .ok_or(CoreError::Config("tv quant stage requires --package <dir>"))?;
    let domain = flag_val(args, "--domain").unwrap_or("default");
    let device_arg = flag_val(args, "--device").unwrap_or("cpu");
    let plan_arg = flag_val(args, "--plan");
    let state_arg = flag_val(args, "--state");
    let out = flag_val(args, "--out");

    reject_remote_uri(pkg, flags.offline, "tv quant stage --package")?;
    if let Some(p) = plan_arg {
        reject_remote_uri(p, flags.offline, "tv quant stage --plan")?;
    }
    if let Some(s) = state_arg {
        reject_remote_uri(s, flags.offline, "tv quant stage --state")?;
    }
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant stage --out")?;
    }

    let pkg_path = Path::new(pkg);
    let current_device = resolve_device_profile(device_arg)?;
    let imported = service.import_package_with_flags(
        pkg_path,
        ImportMode::Reference,
        pkg_path,
        flags.offline,
        QuantCliFlags {
            dry_run: false,
            ..flags
        }
        .to_sdk_flags(),
    )?;

    let compiled_plan: CompiledDevicePlan = if let Some(p) = plan_arg {
        let raw = fs::read_to_string(p)
            .map_err(|err| CoreError::IoError(format!("read compiled plan JSON: {err}")))?;
        serde_json::from_str(&raw).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv quant stage --plan",
                format!("invalid compiled plan JSON: {err}"),
            )
        })?
    } else {
        service.compile_for_device_with_flags(
            &imported.artifact_id,
            &current_device,
            QuantCliFlags {
                dry_run: false,
                ..flags
            }
            .to_sdk_flags(),
        )?
    };

    // Ensure hot-swap domain exists on this service instance.
    ensure_hotswap_domain_initialized(
        service,
        domain,
        &imported.artifact_id,
        compiled_plan.plan_id,
    )?;

    let active_bytes = parse_u64_flag(args, "--active-bytes")?.unwrap_or(1024);
    let staged_bytes =
        parse_u64_flag(args, "--staged-bytes")?.unwrap_or(imported.total_shard_bytes.max(1024));
    let shared_bytes = parse_u64_flag(args, "--shared-bytes")?.unwrap_or(0);
    let scratch_bytes = parse_u64_flag(args, "--scratch-bytes")?.unwrap_or(1024);
    let reserve_bytes = parse_u64_flag(args, "--reserve-bytes")?.unwrap_or(1024);
    let ceiling_bytes =
        parse_u64_flag(args, "--ceiling-bytes")?.unwrap_or(128 * 1024 * 1024 * 1024);
    let warmup_probe_ok = !has_flag(args, "--warmup-fail");
    let requires_requantize = has_flag(args, "--requires-requantize");
    let requires_lossy_export = has_flag(args, "--requires-lossy-export");

    let outcome = service.stage_artifact(&StageArtifactRequest {
        isolation_domain: domain.to_string(),
        artifact_id: imported.artifact_id.clone(),
        compiled_plan: compiled_plan.clone(),
        current_device,
        active_bytes,
        staged_bytes,
        shared_bytes,
        scratch_bytes,
        reserve_bytes,
        ceiling_bytes,
        warmup_probe_ok,
        requires_requantize,
        requires_lossy_export,
        flags: flags.to_sdk_flags(),
    })?;

    // Persist staged state ONLY when `!flags.dry_run` and `outcome.activatable`.
    if !flags.dry_run
        && outcome.activatable
        && let Some(state_str) = state_arg
    {
        let mut store = load_or_init_lifecycle_store(Path::new(state_str))?;
        let token_id = outcome
            .stage_token
            .as_ref()
            .map(|t| format!("stage-{}", &t.candidate_snapshot_id.to_hex()[..16]));
        let entry =
            store
                .domains
                .entry(domain.to_string())
                .or_insert_with(|| PersistedLifecycleDomain {
                    isolation_domain: domain.to_string(),
                    active_generation: 0,
                    previous_generation: None,
                    active_artifact_id: imported.artifact_id.clone(),
                    active_plan_id: compiled_plan.plan_id,
                    previous_artifact_id: None,
                    previous_plan_id: None,
                    staged_artifact_id: None,
                    staged_plan_id: None,
                    staged_snapshot_id: None,
                    staged_token_id: None,
                    staged_base_generation: None,
                });
        entry.staged_artifact_id = Some(imported.artifact_id.clone());
        entry.staged_plan_id = Some(compiled_plan.plan_id);
        entry.staged_snapshot_id = outcome
            .stage_token
            .as_ref()
            .map(|t| t.candidate_snapshot_id);
        entry.staged_token_id = token_id;
        entry.staged_base_generation = Some(entry.active_generation);
        save_lifecycle_store(Path::new(state_str), &store)?;
    }

    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "stage",
        "isolation_domain": outcome.isolation_domain,
        "artifact_id": outcome.artifact_id,
        "plan_id": outcome.plan_id,
        "dry_run": outcome.dry_run,
        "activatable": outcome.activatable,
        "status": if outcome.dry_run { "DRY_RUN_ONLY" } else { "STAGED" },
        "required_peak_bytes": outcome.required_peak_bytes,
        "ceiling_bytes": outcome.ceiling_bytes,
        "stage_token_snapshot_id": outcome.stage_token.as_ref().map(|t| t.candidate_snapshot_id),
        "canonical_digest": outcome.canonical_digest,
    });
    let json = canonical_json_string(&doc)?;
    write_out_if_not_dry_run(out, &[pkg_path], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_activate(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let domain = flag_val(args, "--domain").unwrap_or("default");
    let expected_gen = parse_u64_flag(args, "--expect-generation")?
        .or(parse_u64_flag(args, "--expected-generation")?)
        .ok_or(CoreError::Config(
            "tv quant activate requires --expect-generation <gen>",
        ))?;
    let state_arg = flag_val(args, "--state");
    let out = flag_val(args, "--out");
    if let Some(s) = state_arg {
        reject_remote_uri(s, flags.offline, "tv quant activate --state")?;
    }
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant activate --out")?;
    }

    // If `--state` file is used for cross-process CLI calls, validate CAS & staged token directly.
    if let Some(state_str) = state_arg {
        let state_path = Path::new(state_str);
        let mut store = load_or_init_lifecycle_store(state_path)?;
        let dom = store.domains.get_mut(domain).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "tv quant activate",
                format!("no lifecycle state found for isolation domain `{domain}`"),
            )
        })?;
        if dom.active_generation != expected_gen {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "tv quant activate",
                format!(
                    "CAS generation mismatch: expected {expected_gen}, active {}",
                    dom.active_generation
                ),
            ));
        }
        if flags.dry_run {
            let digest = tensvode_engine_sdk::canonical_cli_parity_digest(
                "quant_activate_dry_run",
                &[
                    ("expected_generation", &expected_gen.to_string()),
                    ("isolation_domain", domain),
                ],
            );
            let doc = serde_json::json!({
                "schema": TV_QUANT_CLI_SCHEMA_V1,
                "command": "activate",
                "isolation_domain": domain,
                "previous_generation": dom.active_generation,
                "active_generation": dom.active_generation,
                "committed": false,
                "dry_run": true,
                "status": "DRY_RUN_ONLY",
                "canonical_digest": digest,
            });
            return canonical_json_string(&doc);
        }
        let Some(snap_id) = dom.staged_snapshot_id else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "tv quant activate",
                "missing activatable StageToken (dry-run stages cannot be activated)",
            ));
        };
        // Q07: Verify staged candidate base generation matches current active generation.
        if dom.staged_base_generation != Some(dom.active_generation) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "tv quant activate",
                format!(
                    "stale staged candidate: staged_base_generation={:?} != active_generation={}",
                    dom.staged_base_generation, dom.active_generation
                ),
            ));
        }
        dom.staged_snapshot_id = None;
        dom.staged_base_generation = None;
        let prev_gen = dom.active_generation;
        let next_gen = prev_gen + 1;
        dom.previous_generation = Some(prev_gen);
        dom.previous_artifact_id = Some(dom.active_artifact_id.clone());
        dom.previous_plan_id = Some(dom.active_plan_id);
        dom.active_generation = next_gen;
        if let Some(art) = dom.staged_artifact_id.take() {
            dom.active_artifact_id = art;
        }
        if let Some(pid) = dom.staged_plan_id.take() {
            dom.active_plan_id = pid;
        }
        dom.staged_token_id = None;
        save_lifecycle_store(state_path, &store)?;

        let digest = tensvode_engine_sdk::canonical_cli_parity_digest(
            "quant_activate",
            &[
                ("active_generation", &next_gen.to_string()),
                ("isolation_domain", domain),
                ("snapshot_id", &snap_id.to_hex()),
            ],
        );
        let doc = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "activate",
            "isolation_domain": domain,
            "previous_generation": prev_gen,
            "active_generation": next_gen,
            "committed": true,
            "dry_run": false,
            "status": "ACTIVATED",
            "canonical_digest": digest,
        });
        let json = canonical_json_string(&doc)?;
        write_out_if_not_dry_run(out, &[state_path], &json, flags.dry_run)?;
        return Ok(json);
    }

    // Direct in-process QuantSdkService activation (refuses missing stage token with exit 64).
    let outcome = service.activate_artifact(&ActivateArtifactRequest {
        isolation_domain: domain.to_string(),
        expected_generation: expected_gen,
        stage_token: None,
        flags: flags.to_sdk_flags(),
    })?;
    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "activate",
        "isolation_domain": outcome.isolation_domain,
        "previous_generation": outcome.previous_generation,
        "active_generation": outcome.active_generation,
        "committed": outcome.committed,
        "dry_run": outcome.dry_run,
        "status": if outcome.dry_run { "DRY_RUN_ONLY" } else { "ACTIVATED" },
        "canonical_digest": outcome.canonical_digest,
    });
    let json = canonical_json_string(&doc)?;
    write_out_if_not_dry_run(out, &[], &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_rollback(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let domain = flag_val(args, "--domain").unwrap_or("default");
    let expected_gen = parse_u64_flag(args, "--expect-generation")?
        .or(parse_u64_flag(args, "--expected-generation")?)
        .ok_or(CoreError::Config(
            "tv quant rollback requires --expect-generation <gen>",
        ))?;
    let bad_page = parse_u64_flag(args, "--bad-page")?;
    let reason = flag_val(args, "--reason").unwrap_or("manual_cli_rollback");
    let state_arg = flag_val(args, "--state");
    let out = flag_val(args, "--out");
    if let Some(s) = state_arg {
        reject_remote_uri(s, flags.offline, "tv quant rollback --state")?;
    }
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant rollback --out")?;
    }

    if let Some(state_str) = state_arg {
        let state_path = Path::new(state_str);
        let mut store = load_or_init_lifecycle_store(state_path)?;
        let dom = store.domains.get_mut(domain).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "tv quant rollback",
                format!("no lifecycle state found for isolation domain `{domain}`"),
            )
        })?;
        if dom.active_generation != expected_gen {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "tv quant rollback",
                format!(
                    "CAS rollback mismatch: expected {expected_gen}, active {}",
                    dom.active_generation
                ),
            ));
        }
        if flags.dry_run {
            let digest = tensvode_engine_sdk::canonical_cli_parity_digest(
                "quant_rollback_dry_run",
                &[
                    ("expected_generation", &expected_gen.to_string()),
                    ("isolation_domain", domain),
                ],
            );
            let doc = serde_json::json!({
                "schema": TV_QUANT_CLI_SCHEMA_V1,
                "command": "rollback",
                "isolation_domain": domain,
                "previous_generation": dom.active_generation,
                "active_generation": dom.active_generation,
                "committed": false,
                "dry_run": true,
                "status": "DRY_RUN_ONLY",
                "canonical_digest": digest,
            });
            return canonical_json_string(&doc);
        }
        let _prev_target = dom.previous_generation.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "tv quant rollback",
                "no previous generation available to roll back to",
            )
        })?;
        let prev_gen = dom.active_generation;
        let next_gen = prev_gen.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv quant rollback",
                "generation counter overflow during rollback",
            )
        })?;
        dom.active_generation = next_gen;
        dom.previous_generation = None;
        if let Some(prev_art) = dom.previous_artifact_id.take() {
            dom.active_artifact_id = prev_art;
        }
        if let Some(prev_plan) = dom.previous_plan_id.take() {
            dom.active_plan_id = prev_plan;
        }
        // Q07: Invalidate all previously staged candidates upon rollback so stale candidates
        // cannot be activated after generation advances.
        dom.staged_artifact_id = None;
        dom.staged_plan_id = None;
        dom.staged_snapshot_id = None;
        dom.staged_token_id = None;
        dom.staged_base_generation = None;
        save_lifecycle_store(state_path, &store)?;

        let digest = tensvode_engine_sdk::canonical_cli_parity_digest(
            "quant_rollback",
            &[
                ("active_generation", &next_gen.to_string()),
                ("isolation_domain", domain),
                ("previous_generation", &prev_gen.to_string()),
            ],
        );
        let doc = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "rollback",
            "isolation_domain": domain,
            "previous_generation": prev_gen,
            "active_generation": next_gen,
            "committed": true,
            "dry_run": false,
            "status": "ROLLED_BACK",
            "canonical_digest": digest,
        });
        let json = canonical_json_string(&doc)?;
        write_out_if_not_dry_run(out, &[state_path], &json, flags.dry_run)?;
        return Ok(json);
    }

    let emergency_bad_page = bad_page.map(|pid| (pid, reason.to_string()));
    let outcome = service.rollback_artifact(&RollbackArtifactRequest {
        isolation_domain: domain.to_string(),
        expected_generation: expected_gen,
        emergency_bad_page,
        flags: flags.to_sdk_flags(),
    })?;
    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "rollback",
        "isolation_domain": outcome.isolation_domain,
        "previous_generation": outcome.previous_generation,
        "active_generation": outcome.active_generation,
        "committed": outcome.committed,
        "dry_run": outcome.dry_run,
        "status": if outcome.dry_run { "DRY_RUN_ONLY" } else { "ROLLED_BACK" },
        "canonical_digest": outcome.canonical_digest,
    });
    let json = canonical_json_string(&doc)?;
    write_out_if_not_dry_run(out, &[], &json, flags.dry_run)?;
    Ok(json)
}

fn ensure_hotswap_domain_initialized(
    service: &QuantSdkService,
    domain: &str,
    artifact_id: &str,
    plan_id: Digest,
) -> CoreResult<()> {
    // Try a dry-run activate probe to see if domain is already registered; otherwise initialize it.
    let probe = service.activate_artifact(&ActivateArtifactRequest {
        isolation_domain: domain.to_string(),
        expected_generation: u64::MAX,
        stage_token: None,
        flags: tensvode_engine_sdk::QuantSdkFlags {
            dry_run: true,
            ..Default::default()
        },
    });
    match probe {
        Err(e) if e.quant_code() == Some(QuantErrorCode::DomainMismatch) => {
            let _ = service.init_hotswap_domain(
                domain,
                artifact_id,
                plan_id,
                BadPageCircuitBreakerConfig::default(),
            )?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn load_or_init_lifecycle_store(path: &Path) -> CoreResult<PersistedLifecycleStore> {
    if !path.is_file() {
        return Ok(PersistedLifecycleStore {
            schema: LIFECYCLE_STATE_SCHEMA_V1.to_string(),
            domains: BTreeMap::new(),
        });
    }
    let raw = fs::read_to_string(path)
        .map_err(|err| CoreError::IoError(format!("read lifecycle state: {err}")))?;
    let store: PersistedLifecycleStore = serde_json::from_str(&raw).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "load_or_init_lifecycle_store",
            format!("invalid lifecycle state JSON: {err}"),
        )
    })?;
    if store.schema != LIFECYCLE_STATE_SCHEMA_V1 {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "load_or_init_lifecycle_store",
            format!("unsupported lifecycle state schema `{}`", store.schema),
        ));
    }
    Ok(store)
}

fn save_lifecycle_store(path: &Path, store: &PersistedLifecycleStore) -> CoreResult<()> {
    let json = canonical_json_string(store)?;
    write_bytes_synced(path, json.as_bytes())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod rocm_preset_tests {
    use super::*;

    #[test]
    fn resolve_device_profile_supports_all_rocm_hardware_presets_and_rejects_unknown() {
        let expected_formats = vec![
            "tv.sym_int4_v1".to_string(),
            "tv.nf4_v1".to_string(),
            "tvq.inkling2.mixed_q4g32_ste_v1".to_string(),
            "tvq.inkling2.mixed_q2g32_ste_v1".to_string(),
        ];

        for alias in ["rocm", "rocm-mi300x", "mi300x", "gfx942"] {
            let p = resolve_device_profile(alias).unwrap();
            assert_eq!(p.provider, "rocm");
            assert_eq!(p.arch_tag, "gfx942");
            assert_eq!(p.alignment_bytes, 4096);
            assert_eq!(p.native_fused_formats, expected_formats);
            assert!(!p.is_simulated);
        }

        for alias in ["rocm-mi355x", "mi355x", "gfx950"] {
            let p = resolve_device_profile(alias).unwrap();
            assert_eq!(p.provider, "rocm");
            assert_eq!(p.arch_tag, "gfx950");
            assert_eq!(p.alignment_bytes, 4096);
            assert_eq!(p.native_fused_formats, expected_formats);
        }

        for alias in ["rocm-r9700", "r9700", "rocm-gfx1201-32g"] {
            let p = resolve_device_profile(alias).unwrap();
            assert_eq!(p.provider, "rocm");
            assert_eq!(p.arch_tag, "gfx1201");
            assert_eq!(p.device_fingerprint, "amd-radeon-ai-pro-r9700-32g");
        }

        for alias in ["rocm-rx9070xt", "rx9070xt", "gfx1201"] {
            let p = resolve_device_profile(alias).unwrap();
            assert_eq!(p.provider, "rocm");
            assert_eq!(p.arch_tag, "gfx1201");
            assert_eq!(p.device_fingerprint, "amd-radeon-rx-9070-xt-16g");
        }

        for alias in ["rocm-strix-halo", "strix-halo", "gfx1151"] {
            let p = resolve_device_profile(alias).unwrap();
            assert_eq!(p.provider, "rocm");
            assert_eq!(p.arch_tag, "gfx1151");
            assert_eq!(p.device_fingerprint, "amd-strix-halo-gfx1151-uma");
        }

        // Negative control: unknown preset fails closed with DomainMismatch.
        assert!(resolve_device_profile("rocm-bogus-gfx9999").is_err());
    }
}
