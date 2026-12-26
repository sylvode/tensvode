//! CLI entry points for standalone `jam.predictor` (`tv-jam-predictor/v1`) materialization,
//! strict offline verification, World/Policy execution (`CPU` & Apple `Metal`), parent EMA
//! reconstruction verification, and `tv-jev-jam-composite/v1` / `tv-jev-forecast/v3` bundle
//! verification (`D04`, `D05`, `D09`, `D10`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensvode_core_config::DocValue;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::inspect_model_path;
use tensvode_engine_builder::jam_metal_backend::{MetalJamDeviceBackend, MetalJamPrecision};
use tensvode_engine_plan::verify_graph;
use tensvode_model_head::{
    ForecastHeadV3, import_readout_dir_to_head_bundle, load_head_bundle_dir,
};
use tensvode_model_ir::{
    ComponentCutValidator, ComponentMode, CutSpec, EnvSnapshot, HeadTensorEntry, InverseMode,
    RightsChain, TV_JEV_FORECAST_SCHEMA_V3,
};
use tensvode_model_jam::{
    JamExecutionReceipt, JamSharedCausalPredictor, JamStandaloneBundle, JamWorldCondition,
    PINNED_JAM_CODE_REPO, PINNED_JAM_CODE_REVISION, PREDICTOR_MANIFEST_FILE,
    load_composite_release_strict, lookup_pinned_jam_profile,
    materialize_jam_predictor_from_source_with_profile, resolve_composite_release_dir,
    run_fixed_composite_candidate_probe, verify_jam_predictor_bundle,
    verify_parent_ema_reconstruction,
};

use crate::component_cli::{flag_val, write_json_file};
use crate::component_safety::{InputArtifactIdentity, OutputAliasGuard};

/// Input JSON fixture schema for `tv component run --mode <world|policy> --fixture <json>` (`D05`, `D09`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JamComponentRunFixture {
    pub batch_size: usize,
    pub seq_len: usize,
    /// Row-major `[batch_size * seq_len * 384]` pre-encoded latent states.
    pub states: Vec<f32>,
    /// `[batch_size * seq_len]` physical timestamps in seconds.
    pub state_time: Vec<f32>,
    /// `[batch_size * seq_len]` valid frame flags.
    pub state_valid: Vec<bool>,
    /// `[batch_size * seq_len]` trajectory/episode identifiers.
    pub episode_ids: Vec<i64>,
    /// Optional World action horizon `H` (`1..=8`).
    #[serde(default)]
    pub horizon: Option<usize>,
    /// Optional normalized 7-DoF World robot actions `[B * T * H * 7]`.
    #[serde(default)]
    pub actions: Option<Vec<f32>>,
    /// Optional raw LIBERO 7-DoF World robot actions `[B * T * H * 7]` (requires `action_norm_bounds`).
    #[serde(default)]
    pub raw_actions: Option<Vec<f32>>,
    /// Optional mutually exclusive PRX `dim`-D condition tokens `[B * T * H * dim]`.
    #[serde(default, alias = "condition_tokens")]
    pub condition_tokens_384: Option<Vec<f32>>,
    /// World condition mask `[B * T * H]`.
    #[serde(default)]
    pub action_mask: Option<Vec<bool>>,
    /// World relative action horizon endpoints `[B * T * H]` in seconds.
    #[serde(default)]
    pub action_time: Option<Vec<f32>>,
    /// Policy pre-encoded instruction token length `L`.
    #[serde(default)]
    pub text_len: Option<usize>,
    /// Policy pre-encoded instruction tokens `[B * L * 384]`.
    #[serde(default)]
    pub text_tokens: Option<Vec<f32>>,
    /// Policy instruction mask `[B * L]`.
    #[serde(default)]
    pub text_mask: Option<Vec<bool>>,
}

/// Output JSON receipt written by `tv component run` (`D05`, `N2`, `N4`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JamComponentRunOutput {
    pub schema: String,
    pub mode: String,
    pub profile: String,
    pub predictor_container_sha256: String,
    pub parent_reads: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub dim: usize,
    pub requested_backend: String,
    pub executed_backend: String,
    pub hardware_device_name: Option<String>,
    pub peak_device_allocated_bytes: Option<usize>,
    pub execution_receipt: JamExecutionReceipt,
    pub valid_mask: Vec<bool>,
    pub hidden: Vec<f32>,
    pub delta: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub successor: Option<Vec<f32>>,
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Checks if `tv component materialize` is targeting `jam.predictor` (`--component jam.predictor`).
#[must_use]
pub fn is_jam_component_selector(comp_arg: Option<&str>) -> bool {
    comp_arg.is_some_and(|c| {
        let low = c.trim().to_ascii_lowercase();
        low == "jam.predictor" || low == "jam_predictor"
    })
}

/// `tv component materialize --input "$SRC" --component jam.predictor --out "$PRED" [--profile <jam-libero-small|jam-robotwin-base>] [--include-action-bounds] [--allow-unpinned]`
pub fn run_jam_component_materialize(
    args: &[String],
    input: &str,
    out_dir: &str,
) -> CoreResult<String> {
    let input_path = Path::new(input);
    let out_p = Path::new(out_dir);
    let include_action_bounds = has_flag(args, "--include-action-bounds");
    let require_pinned = !has_flag(args, "--allow-unpinned");
    let requested_profile = flag_val(args, "--profile");
    if let Some(p) = requested_profile
        && lookup_pinned_jam_profile(p).is_none()
    {
        return Err(CoreError::Config(
            "unknown JAM `--profile`; expected `jam-libero-small` or `jam-robotwin-base`",
        ));
    }

    // Guard output path against input aliasing and non-empty directories BEFORE writing any bytes.
    let input_identity = InputArtifactIdentity::collect(input_path)?;
    input_identity.guard_output_dir(
        out_p,
        &[
            "predictor.json".to_string(),
            "predictor.safetensors".to_string(),
            "tensor_index.json".to_string(),
        ],
    )?;

    // Validate the structural `predictor` region cut via `ComponentCutValidator` (`D04`).
    let env = EnvSnapshot::capture_from_process();
    let (idx, parent_graph) = inspect_model_path(input, &env)?;
    let verified_parent = verify_graph(&parent_graph)?;
    let attr_weights = idx
        .metadata
        .get("profile")
        .and_then(|p| lookup_pinned_jam_profile(p))
        .or_else(|| requested_profile.and_then(lookup_pinned_jam_profile))
        .map_or_else(
            || "Mengmouxu/JAM-LIBERO-Small@b85d02a585c7e2b1f5acf85c1b42408b9354f490".to_string(),
            |s| format!("{}@{}", s.weights_repo, s.weights_revision),
        );
    let cut_spec = CutSpec {
        cut_id: "jam.predictor".to_string(),
        mode: ComponentMode::StandaloneModel,
        target_node_ids: Vec::new(),
        target_layers: Vec::new(),
        target_region_ids: vec!["predictor".to_string()],
        inverse_mode: InverseMode::ParentRequired,
        rights: RightsChain {
            license_id: "JAM-Upstream-Attribution".to_string(),
            parent_artifact_sha256: idx.content_sha256,
            allow_training: true,
            allow_redistribution: false,
            attribution_chain: vec![
                attr_weights,
                format!("{PINNED_JAM_CODE_REPO}@{PINNED_JAM_CODE_REVISION}"),
            ],
        },
        parent_reads_observed: 0,
        declared_parent_digest: None,
        declared_external_state_protocols: Vec::new(),
    };
    let cut_manifest = ComponentCutValidator::extract_and_validate(&verified_parent, &cut_spec)?;

    // Execute pure-Rust atomic decomposition + reload check (`parent_reads == 0`, zero partial bundle on failure).
    let receipt = materialize_jam_predictor_from_source_with_profile(
        input_path,
        out_p,
        require_pinned,
        include_action_bounds,
        requested_profile,
    )?;

    let mut out = BTreeMap::new();
    out.insert(
        "component".to_string(),
        DocValue::Str("jam.predictor".to_string()),
    );
    out.insert(
        "container_sha256".to_string(),
        DocValue::Str(receipt.container_sha256),
    );
    out.insert("cut_id".to_string(), DocValue::Str(cut_manifest.cut_id));
    out.insert(
        "matches_canonical_python_container".to_string(),
        DocValue::Bool(receipt.matches_canonical_python_container),
    );
    out.insert(
        "output_dir".to_string(),
        DocValue::Str(out_p.to_string_lossy().into_owned()),
    );
    out.insert(
        "parent_graph_digest".to_string(),
        DocValue::Str(cut_manifest.parent_graph_digest),
    );
    out.insert(
        "parent_reads".to_string(),
        DocValue::Int(receipt.parent_reads as i64),
    );
    out.insert("profile".to_string(), DocValue::Str(receipt.profile));
    out.insert(
        "safetensors_bytes".to_string(),
        DocValue::Int(receipt.safetensors_bytes as i64),
    );
    out.insert("schema".to_string(), DocValue::Str(receipt.schema));
    out.insert("standalone".to_string(), DocValue::Bool(true));
    out.insert(
        "status".to_string(),
        DocValue::Str("materialized".to_string()),
    );
    out.insert(
        "tensor_count".to_string(),
        DocValue::Int(receipt.tensor_count as i64),
    );
    out.insert(
        "tensor_index_sha256".to_string(),
        DocValue::Str(receipt.tensor_index_sha256),
    );
    out.insert(
        "total_elements".to_string(),
        DocValue::Int(receipt.total_elements as i64),
    );
    Ok(DocValue::Table(out).to_canonical_json())
}

/// `tv component verify --input "$PRED" [--strict] [--offline] [--out "$RECEIPT"]`
pub fn run_component_verify(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .or_else(|| flag_val(args, "--bundle"))
        .ok_or(CoreError::Config(
            "tv component verify requires --input <dir>",
        ))?;
    let strict = has_flag(args, "--strict");
    let offline = has_flag(args, "--offline");
    let out_opt = flag_val(args, "--out");
    let dir = Path::new(input);

    if let Some(out_p) = out_opt {
        let mut guard = OutputAliasGuard::new();
        guard.add_input_path(dir)?;
        guard.guard_output_file(Path::new(out_p))?;
    }

    if crate::component_cli::is_materialized_component_bundle(dir) {
        return crate::component_cli::verify_materialized_component_bundle(
            dir, offline, None, out_opt,
        );
    }

    let receipt = verify_jam_predictor_bundle(dir)?;
    if strict {
        // Strict verification loads all tensors and binds the full predictor offline (`parent_reads == 0`).
        let loaded = JamStandaloneBundle::load_verified(dir)?;
        if loaded.parent_reads() != 0 {
            return Err(CoreError::ArtifactVerify(
                "standalone JAM predictor verification observed non-zero parent_reads",
            ));
        }
        let predictor = JamSharedCausalPredictor::from_bundle(&loaded)?;
        // Deterministic minimal self-check forward (`B=1, T=1, H=1`) proving weights are finite and executable.
        let z = vec![0.01_f32; predictor.config.dim];
        let act = vec![0.05_f32; predictor.config.action_dim];
        let mask = [true];
        let atime = [0.05_f32];
        let cond = JamWorldCondition::NormalizedRobotActions {
            actions: &act,
            mask: &mask,
            action_time: &atime,
            horizon: 1,
        };
        let probe = predictor.forward_world(&z, 1, 1, &[0.0], &[true], &[0], &cond, None)?;
        if probe.successor.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "standalone JAM predictor probe produced non-finite output",
            ));
        }
    }

    let mut out = BTreeMap::new();
    out.insert(
        "container_sha256".to_string(),
        DocValue::Str(receipt.container_sha256),
    );
    out.insert(
        "matches_canonical_python_container".to_string(),
        DocValue::Bool(receipt.matches_canonical_python_container),
    );
    out.insert("offline".to_string(), DocValue::Bool(offline));
    out.insert(
        "parent_reads".to_string(),
        DocValue::Int(receipt.parent_reads as i64),
    );
    out.insert("profile".to_string(), DocValue::Str(receipt.profile));
    out.insert(
        "safetensors_bytes".to_string(),
        DocValue::Int(receipt.safetensors_bytes as i64),
    );
    out.insert("schema".to_string(), DocValue::Str(receipt.schema));
    out.insert("status".to_string(), DocValue::Str("verified".to_string()));
    out.insert("strict".to_string(), DocValue::Bool(strict));
    out.insert(
        "tensor_count".to_string(),
        DocValue::Int(receipt.tensor_count as i64),
    );
    out.insert(
        "tensor_index_sha256".to_string(),
        DocValue::Str(receipt.tensor_index_sha256),
    );
    out.insert(
        "total_elements".to_string(),
        DocValue::Int(receipt.total_elements as i64),
    );
    let json = DocValue::Table(out).to_canonical_json();
    if let Some(out_p) = out_opt {
        write_json_file(Path::new(out_p), &json)?;
    }
    Ok(json)
}

/// `tv component run --input "$PRED" --mode <world|policy> --fixture "$CASE" [--backend <cpu|metal|cuda|rocm|cann>] [--precision <fp32|fp16>] --out "$RESULT"`
pub fn run_component_run(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input").ok_or(CoreError::Config(
        "tv component run requires --input <jam_predictor_dir>",
    ))?;
    let mode = flag_val(args, "--mode")
        .ok_or(CoreError::Config(
            "tv component run requires --mode <world|policy>",
        ))?
        .trim()
        .to_ascii_lowercase();
    if mode != "world" && mode != "policy" {
        return Err(CoreError::Config(
            "invalid --mode for `tv component run`; expected `world` or `policy`",
        ));
    }
    let fixture_path = flag_val(args, "--fixture").ok_or(CoreError::Config(
        "tv component run requires --fixture <json>",
    ))?;
    let out_path = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv component run requires --out <json>"))?;
    let requested_backend = flag_val(args, "--backend")
        .unwrap_or("cpu")
        .trim()
        .to_ascii_lowercase();
    let precision_str = flag_val(args, "--precision").unwrap_or("fp32");

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(Path::new(input))?;
    guard.add_input_path(Path::new(fixture_path))?;
    guard.guard_output_file(Path::new(out_path))?;

    let bundle = JamStandaloneBundle::load_verified(Path::new(input))?;
    let parent_reads = bundle.parent_reads();
    if parent_reads != 0 {
        return Err(CoreError::ArtifactVerify(
            "standalone JAM predictor run observed non-zero parent_reads",
        ));
    }
    let mut predictor = JamSharedCausalPredictor::from_bundle(&bundle)?;

    // Fail-closed device selection: NEVER disguise a CPU fallback as GPU execution (`Anti-Fake-Green` Gate 1).
    let mut metal_handle: Option<Arc<MetalJamDeviceBackend>> = None;
    let executed_backend = match requested_backend.as_str() {
        "cpu" => {
            if !precision_str.eq_ignore_ascii_case("fp32")
                && !precision_str.eq_ignore_ascii_case("f32")
            {
                return Err(CoreError::Unsupported(
                    "CPU JAM predictor supports fp32 only; mixed-precision fp16 requires a GPU backend",
                ));
            }
            "cpu".to_string()
        }
        "metal" => {
            let prec = MetalJamPrecision::parse_strict(precision_str)?;
            let backend = Arc::new(MetalJamDeviceBackend::new(prec)?);
            predictor = predictor.with_backend(backend.clone());
            metal_handle = Some(backend);
            "metal".to_string()
        }
        "cuda" => {
            return Err(CoreError::Unsupported(
                "CUDA JAM predictor kernel backend is not available on this host (CPU fallback refused)",
            ));
        }
        "rocm" => {
            return Err(CoreError::Unsupported(
                "ROCm JAM predictor kernel backend is not available on this host (CPU fallback refused)",
            ));
        }
        "cann" => {
            return Err(CoreError::Unsupported(
                "CANN JAM predictor kernel backend is not available on this host (CPU fallback refused)",
            ));
        }
        _ => {
            return Err(CoreError::Config(
                "invalid --backend for `tv component run`; expected `cpu`, `metal`, `cuda`, `rocm`, or `cann`",
            ));
        }
    };

    let raw_fix = fs::read_to_string(fixture_path)
        .map_err(|e| CoreError::IoError(format!("read fixture {fixture_path}: {e}")))?;
    let fix: JamComponentRunFixture = serde_json::from_str(&raw_fix)
        .map_err(|_| CoreError::Config("malformed JSON fixture for `tv component run`"))?;

    let result = if mode == "world" {
        let horizon = fix.horizon.unwrap_or(2);
        let mask = fix
            .action_mask
            .as_deref()
            .ok_or(CoreError::Config("world fixture requires `action_mask`"))?;
        let atime = fix
            .action_time
            .as_deref()
            .ok_or(CoreError::Config("world fixture requires `action_time`"))?;

        let mut active_kinds = 0_usize;
        if fix.actions.is_some() {
            active_kinds += 1;
        }
        if fix.raw_actions.is_some() {
            active_kinds += 1;
        }
        if fix.condition_tokens_384.is_some() {
            active_kinds += 1;
        }
        if active_kinds != 1 {
            return Err(CoreError::Config(
                "world fixture requires exactly ONE mutually exclusive condition input (`actions`, `raw_actions`, or `condition_tokens_384`)",
            ));
        }

        let cond = if let Some(ref acts) = fix.actions {
            JamWorldCondition::NormalizedRobotActions {
                actions: acts,
                mask,
                action_time: atime,
                horizon,
            }
        } else if let Some(ref raw_acts) = fix.raw_actions {
            JamWorldCondition::RawLiberoRobotActions {
                raw_actions: raw_acts,
                mask,
                action_time: atime,
                horizon,
            }
        } else {
            let toks = fix
                .condition_tokens_384
                .as_deref()
                .ok_or(CoreError::Config("missing condition_tokens_384"))?;
            JamWorldCondition::PreProjectedTokens384 {
                tokens: toks,
                mask,
                action_time: atime,
                horizon,
            }
        };

        let out = predictor.forward_world(
            &fix.states,
            fix.batch_size,
            fix.seq_len,
            &fix.state_time,
            &fix.state_valid,
            &fix.episode_ids,
            &cond,
            None,
        )?;
        JamComponentRunOutput {
            schema: "tv-jam-run-receipt/v1".to_string(),
            mode,
            profile: bundle.manifest.profile,
            predictor_container_sha256: bundle.manifest.container_sha256,
            parent_reads,
            batch_size: out.batch_size,
            seq_len: out.seq_len,
            dim: out.dim,
            requested_backend,
            executed_backend,
            hardware_device_name: metal_handle
                .as_ref()
                .map(|m| m.hardware_device_name().to_string()),
            peak_device_allocated_bytes: metal_handle
                .as_ref()
                .and_then(|m| m.peak_allocated_bytes()),
            execution_receipt: out.receipt,
            valid_mask: out.valid_mask,
            hidden: out.hidden,
            delta: out.delta,
            successor: Some(out.successor),
        }
    } else {
        let text_len = fix
            .text_len
            .ok_or(CoreError::Config("policy fixture requires `text_len`"))?;
        let text_tokens = fix
            .text_tokens
            .as_deref()
            .ok_or(CoreError::Config("policy fixture requires `text_tokens`"))?;
        let text_mask = fix
            .text_mask
            .as_deref()
            .ok_or(CoreError::Config("policy fixture requires `text_mask`"))?;
        let out = predictor.forward_policy(
            &fix.states,
            fix.batch_size,
            fix.seq_len,
            &fix.state_time,
            &fix.state_valid,
            &fix.episode_ids,
            text_tokens,
            text_mask,
            text_len,
            None,
        )?;
        JamComponentRunOutput {
            schema: "tv-jam-run-receipt/v1".to_string(),
            mode,
            profile: bundle.manifest.profile,
            predictor_container_sha256: bundle.manifest.container_sha256,
            parent_reads,
            batch_size: out.batch_size,
            seq_len: out.seq_len,
            dim: out.dim,
            requested_backend,
            executed_backend,
            hardware_device_name: metal_handle
                .as_ref()
                .map(|m| m.hardware_device_name().to_string()),
            peak_device_allocated_bytes: metal_handle
                .as_ref()
                .and_then(|m| m.peak_allocated_bytes()),
            execution_receipt: out.receipt,
            valid_mask: out.valid_mask,
            hidden: out.hidden,
            delta: out.delta,
            successor: None,
        }
    };

    let json = serde_json::to_string_pretty(&result)
        .map_err(|e| CoreError::IoError(format!("serialize JamComponentRunOutput: {e}")))?;
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

/// `tv component reconstruct --bundle "$PRED" --parent "$SRC" [--out "$REPORT"]` for `tv-jam-predictor/v1` (`D04` §5).
pub fn run_jam_component_reconstruct(args: &[String], bundle_dir: &Path) -> CoreResult<String> {
    let parent = flag_val(args, "--parent").ok_or(CoreError::Config(
        "standalone jam.predictor contains only the 129 predictor tensors; full 718-tensor parent verification requires `--parent <model.ckpt|jam_dir>` (D04 §5)",
    ))?;
    let out_opt = flag_val(args, "--out");
    let parent_p = Path::new(parent);
    if let Some(out_p) = out_opt {
        let mut guard = OutputAliasGuard::new();
        guard.add_input_path(bundle_dir)?;
        guard.add_input_path(parent_p)?;
        guard.guard_output_file(Path::new(out_p))?;
    }
    let ckpt_file = if parent_p.is_dir() {
        parent_p.join("model.ckpt")
    } else {
        parent_p.to_path_buf()
    };
    let require_pinned = !has_flag(args, "--allow-unpinned");
    let bundle = JamStandaloneBundle::load_verified(bundle_dir)?;
    let pred_tensors: Vec<HeadTensorEntry> = bundle.tensors.into_values().collect();
    let total_checked =
        verify_parent_ema_reconstruction(&ckpt_file, &pred_tensors, require_pinned)?;
    let restored_count = pred_tensors.len();

    let mut out = BTreeMap::new();
    out.insert(
        "non_predictor_tensors_preserved".to_string(),
        DocValue::Int((total_checked.saturating_sub(restored_count)) as i64),
    );
    out.insert(
        "predictor_tensors_reconstructed".to_string(),
        DocValue::Int(restored_count as i64),
    );
    out.insert(
        "status".to_string(),
        DocValue::Str("parent_ema_reconstructed_exact".to_string()),
    );
    out.insert(
        "total_ema_tensors".to_string(),
        DocValue::Int(total_checked as i64),
    );
    let json = DocValue::Table(out).to_canonical_json();
    if let Some(out_p) = out_opt {
        write_json_file(Path::new(out_p), &json)?;
    }
    Ok(json)
}

/// Intercepts `tv compose verify --model "$OUT" --strict --offline` (and `--bundle "$OUT"`)
/// when targeting a `tv-jev-jam-composite/v1` release directory, a `tv-jam-predictor/v1` bundle,
/// or a standalone `tv-jev-forecast/v3` readout/bundle directory (`D02`, `D08`, `D09`).
pub fn try_run_jam_or_composite_compose_verify(args: &[String]) -> Option<CoreResult<String>> {
    let target_str = flag_val(args, "--bundle").or_else(|| flag_val(args, "--model"))?;
    let target = Path::new(target_str);
    if !target.is_dir() {
        return None;
    }
    let strict = has_flag(args, "--strict");
    let offline = has_flag(args, "--offline");
    let receipt_opt = flag_val(args, "--receipt");
    let out_opt = flag_val(args, "--out");

    // 1. `tv-jev-jam-composite/v1` release root (`current`) or immutable release dir (`composite.json`)
    if target.join("composite.json").is_file() || target.join("current").exists() {
        return Some((|| -> CoreResult<String> {
            let resolved = resolve_composite_release_dir(target)?;
            let (pred, manifest, release_digest) = load_composite_release_strict(&resolved)?;
            run_fixed_composite_candidate_probe(&pred)?;
            let mut m = BTreeMap::new();
            m.insert(
                "allow_degrade_to_linear".to_string(),
                DocValue::Bool(manifest.allow_degrade_to_linear),
            );
            m.insert(
                "default_jam_enabled".to_string(),
                DocValue::Bool(manifest.default_jam_enabled),
            );
            m.insert(
                "has_lora".to_string(),
                DocValue::Bool(manifest.lora_safetensors.is_some()),
            );
            m.insert(
                "jam_container_sha256".to_string(),
                DocValue::Str(pred.jam.container_sha256.clone()),
            );
            m.insert("offline".to_string(), DocValue::Bool(offline));
            m.insert("parent_reads".to_string(), DocValue::Int(0));
            m.insert("release_digest".to_string(), DocValue::Str(release_digest));
            m.insert("release_id".to_string(), DocValue::Str(manifest.release_id));
            m.insert("schema".to_string(), DocValue::Str(manifest.schema));
            m.insert("status".to_string(), DocValue::Str("verified".to_string()));
            m.insert("strict".to_string(), DocValue::Bool(strict));
            m.insert(
                "training_stage".to_string(),
                DocValue::Str(manifest.training_stage),
            );
            let json = DocValue::Table(m).to_canonical_json();
            if let Some(rp) = receipt_opt {
                write_json_file(Path::new(rp), &json)?;
            }
            if let Some(op) = out_opt {
                write_json_file(Path::new(op), &json)?;
            }
            Ok(json)
        })());
    }

    // 2. Standalone `tv-jam-predictor/v1` bundle (`predictor.json`)
    if target.join(PREDICTOR_MANIFEST_FILE).is_file() {
        let mut forwarded = vec![
            "tv".to_string(),
            "component".to_string(),
            "verify".to_string(),
            "--input".to_string(),
            target_str.to_string(),
        ];
        if strict {
            forwarded.push("--strict".to_string());
        }
        if offline {
            forwarded.push("--offline".to_string());
        }
        if let Some(op) = out_opt.or(receipt_opt) {
            forwarded.push("--out".to_string());
            forwarded.push(op.to_string());
        }
        return Some(run_component_verify(&forwarded));
    }

    // 3. Standalone `tv-jev-forecast/v3` bundle or readout dir invoked with `--model "$OUT" --strict --offline`
    //    when `--bundle` was omitted (`S0` verification contract).
    if flag_val(args, "--bundle").is_none()
        && (target.join("head_bundle.json").is_file()
            || target.join("decision_config.json").is_file())
    {
        return Some((|| -> CoreResult<String> {
            let head = if target.join("head_bundle.json").is_file() {
                load_head_bundle_dir(target)?
            } else {
                import_readout_dir_to_head_bundle(target)?.0
            };
            head.validate_strict(&head.base_content_sha256)?;
            if head.schema == TV_JEV_FORECAST_SCHEMA_V3 {
                let v3 = ForecastHeadV3::from_head_bundle(&head)?;
                v3.validate()?;
            }
            let sha = head.content_sha256();
            let mut m = BTreeMap::new();
            m.insert(
                "base_content_sha256".to_string(),
                DocValue::Str(head.base_content_sha256),
            );
            m.insert("bundle_sha256".to_string(), DocValue::Str(sha));
            m.insert("offline".to_string(), DocValue::Bool(offline));
            m.insert("schema".to_string(), DocValue::Str(head.schema));
            m.insert("status".to_string(), DocValue::Str("verified".to_string()));
            m.insert("strict".to_string(), DocValue::Bool(strict));
            let json = DocValue::Table(m).to_canonical_json();
            if let Some(rp) = receipt_opt {
                write_json_file(Path::new(rp), &json)?;
            }
            if let Some(op) = out_opt {
                write_json_file(Path::new(op), &json)?;
            }
            Ok(json)
        })());
    }

    None
}
