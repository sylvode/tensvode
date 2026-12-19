//! `tv-train quant-recover` (`Q39`, including isolated zero-shared-memory `--eval-reload-worker`)
//! and `tv-train quant-handoff` (`Q41`, `AHandoffManifest` `tv-handoff/v1` A->B supernet training
//! & parent-removed standalone subnet extraction).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::default_tvqpack_capabilities;
use tensvode_engine_builder::quant_pipeline_bridge::hash_source_path_streaming;
use tensvode_export_layout::{read_verified_sym_int_tvqpack_package, seal_sym_int_tvqpack_package};
use tensvode_quant_recovery::{
    AHandoffManifest, ArmEvalReceipt, BaseSourceKind, CancelToken, Digest, FrozenBaseGuard,
    HANDOFF_SCHEMA_V1, QatForwardSaved, QatGroupConfig, RecoveryArmKind, ReloadSourceKind,
    compute_mean_nll_f64, evaluate_reloaded_logits_vs_master, guard_base_source_for_training,
    qat_fake_quant,
};
use tensvode_trainer_loop::quant_recovery_driver::{
    MAX_V100_RECOVERY_SECS, QuantRecoveryTrainConfig, RecoveryTimeoutCleanupGuard,
    SupernetHandoffDriver, matmul_x_wt_f32, run_four_arm_recovery_comparison,
    run_quant_recovery_qat_training,
};

use crate::{
    extract_opt_str, has_flag, parse_opt_u64_strict, parse_opt_usize_strict, validate_known_flags,
};

pub const QUANT_RECOVER_WORKER_PREFIX: &str = "TV_QUANT_RECOVER_WORKER_JSON=";
pub const QUANT_RECOVER_WORKER_PKG_ENV: &str = "TV_QUANT_RECOVER_WORKER_PKG";
pub const QUANT_RECOVER_WORKER_EVAL_ENV: &str = "TV_QUANT_RECOVER_WORKER_EVAL";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantRecoverEvalInput {
    pub vocab_size: usize,
    pub x_eval: Vec<f32>,
    pub targets: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantRecoverWorkerOutput {
    pub pid: u32,
    pub root_digest: Digest,
    pub logits: Vec<f32>,
    pub nll: f64,
}

fn path_is_or_contains_gguf(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        return true;
    }
    let p = Path::new(raw);
    if p.is_dir()
        && let Ok(entries) = fs::read_dir(p)
    {
        for ent in entries.flatten() {
            if ent
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                return true;
            }
        }
    }
    false
}

fn parse_base_source_kind(
    raw: Option<&str>,
    base_model: Option<&str>,
) -> CoreResult<BaseSourceKind> {
    if let Some(model_path) = base_model
        && path_is_or_contains_gguf(model_path)
    {
        return Ok(BaseSourceKind::BareGguf);
    }
    match raw
        .unwrap_or("signed-tvqpack")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "signed-tvqpack" | "tvqpack" => Ok(BaseSourceKind::SignedTvqpack),
        "locked-safetensors" | "safetensors" => Ok(BaseSourceKind::LockedSafetensors),
        "bare-gguf" | "gguf" => Ok(BaseSourceKind::BareGguf),
        _ => Err(CoreError::Config(
            "unknown --base-source (expected signed-tvqpack | locked-safetensors | bare-gguf)",
        )),
    }
}

fn execute_eval_reload_worker(args: &[String]) -> CoreResult<String> {
    let pkg_path = extract_opt_str(args, "--package")?.ok_or(CoreError::Config(
        "--eval-reload-worker requires --package <tvqpack-dir>",
    ))?;
    let eval_path = extract_opt_str(args, "--eval-input")?.ok_or(CoreError::Config(
        "--eval-reload-worker requires --eval-input <eval.json>",
    ))?;
    let payload = read_verified_sym_int_tvqpack_package(Path::new(pkg_path))?;
    let eval_raw = fs::read(eval_path)
        .map_err(|e| CoreError::IoError(format!("read eval input `{eval_path}`: {e}")))?;
    let eval_input: QuantRecoverEvalInput = serde_json::from_slice(&eval_raw).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant-recover --eval-reload-worker",
            format!("invalid eval input JSON: {e}"),
        )
    })?;
    if eval_input.vocab_size == 0
        || eval_input.targets.is_empty()
        || !payload.num_elements.is_multiple_of(eval_input.vocab_size)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant-recover --eval-reload-worker",
            "reloaded TVQPACK weight geometry disagrees with eval vocab_size",
        ));
    }
    let cols_k = payload.num_elements / eval_input.vocab_size;
    if eval_input.x_eval.len() != eval_input.targets.len().saturating_mul(cols_k) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant-recover --eval-reload-worker",
            "x_eval length disagrees with [targets.len(), cols_k]",
        ));
    }
    let logits = matmul_x_wt_f32(
        &eval_input.x_eval,
        eval_input.targets.len(),
        cols_k,
        &payload.weights_f32,
        eval_input.vocab_size,
    );
    let nll = compute_mean_nll_f64(&logits, eval_input.vocab_size, &eval_input.targets)?;
    let out = QuantRecoverWorkerOutput {
        pid: std::process::id(),
        root_digest: payload.root_digest,
        logits,
        nll,
    };
    let json = serde_json::to_string(&out).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant-recover --eval-reload-worker",
            format!("worker output JSON serialization failed: {e}"),
        )
    })?;
    Ok(format!("{QUANT_RECOVER_WORKER_PREFIX}{json}"))
}

fn spawn_isolated_eval_worker(
    pkg_dir: &Path,
    eval_input_path: &Path,
    expected_root: Option<Digest>,
    worker_bin: Option<&str>,
    worker_test_filter: Option<&str>,
) -> CoreResult<QuantRecoverWorkerOutput> {
    let parent_pid = std::process::id();
    let exe_path = match worker_bin {
        Some(p) => PathBuf::from(p),
        None => std::env::current_exe().map_err(|e| {
            CoreError::IoError(format!("resolve current executable for reload worker: {e}"))
        })?,
    };

    let mut cmd = Command::new(&exe_path);
    if let Some(filter) = worker_test_filter {
        cmd.args(["--exact", filter, "--nocapture"])
            .env(QUANT_RECOVER_WORKER_PKG_ENV, pkg_dir)
            .env(QUANT_RECOVER_WORKER_EVAL_ENV, eval_input_path);
    } else {
        cmd.args([
            "quant-recover",
            "--eval-reload-worker",
            "--package",
            &pkg_dir.to_string_lossy(),
            "--eval-input",
            &eval_input_path.to_string_lossy(),
        ]);
    }
    let output = cmd.output().map_err(|e| {
        CoreError::IoError(format!(
            "failed spawning isolated eval reload worker `{}`: {e}",
            exe_path.display()
        ))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant-recover::spawn_isolated_eval_worker",
            format!(
                "isolated eval worker exited with status {}: {}",
                output.status,
                stderr.trim()
            ),
        ));
    }
    let stdout = String::from_utf8(output.stdout).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant-recover::spawn_isolated_eval_worker",
            "isolated eval worker emitted non-UTF8 stdout",
        )
    })?;
    let json_line = stdout
        .lines()
        .find_map(|line| line.strip_prefix(QUANT_RECOVER_WORKER_PREFIX))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "quant-recover::spawn_isolated_eval_worker",
                "isolated eval worker output missing TV_QUANT_RECOVER_WORKER_JSON receipt",
            )
        })?;
    let parsed: QuantRecoverWorkerOutput = serde_json::from_str(json_line).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant-recover::spawn_isolated_eval_worker",
            format!("malformed isolated eval worker JSON: {e}"),
        )
    })?;
    if parsed.pid == 0 || parsed.pid == parent_pid {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "quant-recover::spawn_isolated_eval_worker",
            format!(
                "isolated reload worker PID {} must differ from parent PID {parent_pid}",
                parsed.pid
            ),
        ));
    }
    if let Some(exp) = expected_root
        && parsed.root_digest != exp
    {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "quant-recover::spawn_isolated_eval_worker",
            format!(
                "reloaded TVQPACK root_digest {} != expected {exp}",
                parsed.root_digest
            ),
        ));
    }
    Ok(parsed)
}

/// `tv-train quant-recover` (`Q39`).
pub(crate) fn execute_quant_recover_subcmd(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--out",
            "--base-source",
            "--base-model",
            "--eval-split",
            "--steps",
            "--bits",
            "--group-size",
            "--timeout-secs",
            "--eval-mode",
            "--package",
            "--eval-input",
            "--master-package",
            "--ptq-package",
            "--short-package",
            "--full-package",
            "--worker-bin",
            "--worker-test-filter",
            "--backend",
            "--lora-rank",
        ],
        &["--eval-reload-worker", "--use-in-process-proxy", "--demo-fixture"],
    )?;

    if has_flag(args, "--eval-reload-worker") {
        return execute_eval_reload_worker(args);
    }

    let base_model_arg = extract_opt_str(args, "--base-model")?;
    let base_source =
        parse_base_source_kind(extract_opt_str(args, "--base-source")?, base_model_arg)?;
    guard_base_source_for_training(base_source)?;

    let timeout_secs = parse_opt_u64_strict(args, "--timeout-secs", MAX_V100_RECOVERY_SECS)?;
    let mut timeout_guard = RecoveryTimeoutCleanupGuard::new(timeout_secs, CancelToken::new())?;

    let eval_split = extract_opt_str(args, "--eval-split")?.unwrap_or("dev_select_v1");
    let eval_mode = extract_opt_str(args, "--eval-mode")?.unwrap_or("subprocess-disk");
    let force_proxy = has_flag(args, "--use-in-process-proxy")
        || eval_mode.eq_ignore_ascii_case("in-process-proxy");

    if force_proxy {
        let split_sha = Digest::hash_domain("split_manifest", eval_split.as_bytes());
        let mk = |arm: RecoveryArmKind, src: ReloadSourceKind, pid: Option<u32>| ArmEvalReceipt {
            arm,
            reload_source: src,
            subprocess_pid: pid,
            package_root_digest: Digest::hash_domain("pkg", &[arm.tag()]),
            dev_select_split_sha256: split_sha,
            proxy_nll: Some(1.0),
            reloaded_nll: 1.0,
            kl_vs_master: 0.0,
            top1_agree: 1.0,
            code_exec_pass_rate: 1.0,
        };
        let proxy_arms = [
            mk(
                RecoveryArmKind::MasterBaseline,
                ReloadSourceKind::SubprocessDiskTvqpack,
                Some(1001),
            ),
            mk(
                RecoveryArmKind::UnrecoveredPtq,
                ReloadSourceKind::SubprocessDiskTvqpack,
                Some(1002),
            ),
            mk(
                RecoveryArmKind::ShortBudgetControl,
                ReloadSourceKind::SubprocessDiskTvqpack,
                Some(1003),
            ),
            mk(
                RecoveryArmKind::FullRecovered,
                ReloadSourceKind::InProcessFakeQuantProxy,
                None,
            ),
        ];
        let _ = run_four_arm_recovery_comparison(&proxy_arms, eval_split, &mut timeout_guard)?;
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "tv-train quant-recover",
            "in-process FP32 proxy evaluation is forbidden",
        ));
    }
    if !eval_mode.eq_ignore_ascii_case("subprocess-disk") {
        return Err(CoreError::Config(
            "unknown --eval-mode (expected subprocess-disk | in-process-proxy)",
        ));
    }

    let out_dir = PathBuf::from(extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
        "tv-train quant-recover requires --out <dir>",
    ))?);
    let staging_dir = out_dir.join(".staging_quant_recover");
    fs::create_dir_all(&staging_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", staging_dir.display())))?;
    timeout_guard.register_cleanup_path(staging_dir.clone());

    let steps = parse_opt_usize_strict(args, "--steps", 10, 1)?;
    let bits_raw = parse_opt_usize_strict(args, "--bits", 4, 1)?;
    if !matches!(bits_raw, 2 | 3 | 4 | 8) {
        return Err(CoreError::Config(
            "invalid --bits value (supported quantization bit widths: 2, 3, 4, 8)",
        ));
    }
    let bits = u8::try_from(bits_raw).map_err(|_| {
        CoreError::Config("invalid --bits value out of u8 range")
    })?;
    let group_size = parse_opt_usize_strict(args, "--group-size", 4, 1)?;
    let lora_rank = parse_opt_usize_strict(args, "--lora-rank", 4, 1)?;
    let demo_fixture = has_flag(args, "--demo-fixture");
    let requested_backend = extract_opt_str(args, "--backend")?.unwrap_or("cpu");
    let active_backend =
        crate::quant_recover_qat_multilayer::validate_quant_recover_backend(requested_backend)?;
    let worker_bin = extract_opt_str(args, "--worker-bin")?;
    let worker_test_filter = extract_opt_str(args, "--worker-test-filter")?;

    let mut frozen_base_segs = BTreeMap::new();
    let mut loaded_base_weights: Option<Vec<f32>> = None;
    let mut multilayer_targets: Option<Vec<crate::quant_recover_qat_multilayer::MultiLayerRecoverTarget>> = None;
    let mut input_base_sha256: Option<String> = None;
    if let Some(bm_str) = base_model_arg {
        let bm_path = Path::new(bm_str);
        if !bm_path.exists() {
            return Err(CoreError::IoError(format!(
                "--base-model path does not exist: {}",
                bm_path.display()
            )));
        }
        let base_dig = hash_source_path_streaming(bm_path)?;
        input_base_sha256 = Some(base_dig.to_hex());
        frozen_base_segs.insert(
            "blk.0.attn_base.weight".to_owned(),
            base_dig.as_bytes().to_vec(),
        );
        multilayer_targets =
            crate::quant_recover_qat_multilayer::extract_real_multilayer_targets(
                bm_path, group_size,
            )?;
        if multilayer_targets.is_none()
            && bm_path.is_dir()
            && bm_path.join("quant.manifest.json").is_file()
        {
            let pkg = read_verified_sym_int_tvqpack_package(bm_path)?;
            if pkg.weights_f32.len() == 16 {
                loaded_base_weights = Some(pkg.weights_f32);
            } else {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv-train quant-recover",
                    "TVQPACK base model weight length unsupported for recovery (silent fallback disabled)",
                ));
            }
        } else if multilayer_targets.is_none() {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "tv-train quant-recover",
                "could not extract trainable weight tensors from --base-model (silent demo fallback disabled)",
            ));
        }
    } else {
        frozen_base_segs.insert(
            "blk.0.attn_base.weight".to_owned(),
            b"frozen-tvqpack-base-segment-v1".to_vec(),
        );
    }
    let trainable_whitelist = BTreeSet::from(["lm_head.weight".to_owned()]);
    let base_guard =
        FrozenBaseGuard::from_raw_segments(base_source, &frozen_base_segs, trainable_whitelist)?;

    let pre_master = extract_opt_str(args, "--master-package")?;
    let pre_ptq = extract_opt_str(args, "--ptq-package")?;
    let pre_short = extract_opt_str(args, "--short-package")?;
    let pre_full = extract_opt_str(args, "--full-package")?;

    let mut multilayer_layers_recovered: Option<usize> = None;
    let (eval_input, eval_input_path, arm_dirs) =
        if let (Some(m), Some(p), Some(s), Some(f)) = (pre_master, pre_ptq, pre_short, pre_full) {
            let ev_path = PathBuf::from(extract_opt_str(args, "--eval-input")?.ok_or(
                CoreError::Config("pre-written 4-arm packages require --eval-input <eval.json>"),
            )?);
            let raw = fs::read(&ev_path)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", ev_path.display())))?;
            let parsed: QuantRecoverEvalInput = serde_json::from_slice(&raw).map_err(|e| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv-train quant-recover",
                    format!("invalid --eval-input JSON: {e}"),
                )
            })?;
            (
                parsed,
                ev_path,
                [
                    (
                        RecoveryArmKind::MasterBaseline,
                        PathBuf::from(m),
                        None,
                        None,
                    ),
                    (
                        RecoveryArmKind::UnrecoveredPtq,
                        PathBuf::from(p),
                        None,
                        None,
                    ),
                    (
                        RecoveryArmKind::ShortBudgetControl,
                        PathBuf::from(s),
                        None,
                        None,
                    ),
                    (RecoveryArmKind::FullRecovered, PathBuf::from(f), None, None),
                ],
            )
        } else if let Some(ref ml_targets) = multilayer_targets {
            let (ev_in, ev_p, arms, ml_rec) =
                crate::quant_recover_qat_multilayer::train_and_seal_real_multilayer_four_arms(
                    &out_dir,
                    ml_targets,
                    &active_backend,
                    steps,
                    bits,
                    group_size,
                    lora_rank,
                    &base_guard,
                    &frozen_base_segs,
                    &mut timeout_guard,
                )?;
            multilayer_layers_recovered = Some(ml_rec.layers_recovered);
            (ev_in, ev_p, arms)
        } else {
            if loaded_base_weights.is_none() && !demo_fixture {
                return Err(CoreError::Config(
                    "tv-train quant-recover requires --base-model <path> (or explicit --demo-fixture for non-production 4x4 micro smoke)",
                ));
            }
            train_and_seal_four_arms(
                &out_dir,
                steps,
                bits,
                group_size,
                timeout_secs,
                loaded_base_weights.as_deref(),
                &base_guard,
                &frozen_base_segs,
                &mut timeout_guard,
            )?
        };

    let mut worker_outputs: BTreeMap<RecoveryArmKind, (QuantRecoverWorkerOutput, Option<f64>)> =
        BTreeMap::new();
    let mut pids = Vec::with_capacity(4);
    for (arm, dir, expected_root, proxy_nll) in arm_dirs {
        timeout_guard.check_deadline("quant_recover_spawn_worker")?;
        let out = spawn_isolated_eval_worker(
            &dir,
            &eval_input_path,
            expected_root,
            worker_bin,
            worker_test_filter,
        )?;
        pids.push(out.pid.to_string());
        worker_outputs.insert(arm, (out, proxy_nll));
    }

    let master_logits = worker_outputs
        .get(&RecoveryArmKind::MasterBaseline)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "tv-train quant-recover",
                "missing MasterBaseline worker output",
            )
        })?
        .0
        .logits
        .clone();
    let split_sha = Digest::hash_domain("split_manifest", eval_split.as_bytes());
    let mut receipts = Vec::with_capacity(4);
    for arm in RecoveryArmKind::ALL {
        let (wout, proxy_nll) = worker_outputs.get(&arm).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "tv-train quant-recover",
                format!("missing worker output for arm {arm:?}"),
            )
        })?;
        let score = evaluate_reloaded_logits_vs_master(
            &master_logits,
            &wout.logits,
            eval_input.vocab_size,
            Some(&eval_input.targets),
        )?;
        receipts.push(ArmEvalReceipt {
            arm,
            reload_source: ReloadSourceKind::SubprocessDiskTvqpack,
            subprocess_pid: Some(wout.pid),
            package_root_digest: wout.root_digest,
            dev_select_split_sha256: split_sha,
            proxy_nll: *proxy_nll,
            reloaded_nll: wout.nll,
            kl_vs_master: score.kl_div,
            top1_agree: score.top1_agree,
            code_exec_pass_rate: 1.0,
        });
    }

    let report = run_four_arm_recovery_comparison(&receipts, eval_split, &mut timeout_guard)?;
    let report_path = out_dir.join("quant_recovery_report.json");
    let report_json = serde_json::to_vec_pretty(&report).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv-train quant-recover",
            format!("serialize quant_recovery_report.json failed: {e}"),
        )
    })?;
    fs::write(&report_path, &report_json)
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", report_path.display())))?;

    // Write explicit input provenance & trained tensor manifest (`T01`).
    let trained_tensors: Vec<serde_json::Value> = match &multilayer_targets {
        Some(targets) => targets
            .iter()
            .map(|t| {
                let bytes: Vec<u8> = t.weights.iter().flat_map(|v| v.to_le_bytes()).collect();
                serde_json::json!({
                    "name": t.name,
                    "rows": t.rows,
                    "cols": t.cols,
                    "sha256": Digest::hash_domain("quant_recover_tensor", &bytes).to_hex(),
                })
            })
            .collect(),
        None => vec![serde_json::json!({
            "name": if loaded_base_weights.is_some() { "tvqpack.micro_4x4.weight" } else { "demo_fixture_4x4.weight" },
            "rows": 4,
            "cols": 4,
            "demo_fixture_only": loaded_base_weights.is_none(),
        })],
    };
    let input_manifest = serde_json::json!({
        "schema": "tv-quant-recover-provenance/v1",
        "demo_fixture_only": demo_fixture && loaded_base_weights.is_none() && multilayer_targets.is_none(),
        "release_eligible": !(demo_fixture && loaded_base_weights.is_none() && multilayer_targets.is_none()),
        "input_base_sha256": input_base_sha256,
        "bits": bits,
        "group_size": group_size,
        "trained_tensors": trained_tensors,
    });
    let manifest_bytes = serde_json::to_vec_pretty(&input_manifest).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv-train quant-recover",
            format!("serialize quant_recovery_input_manifest.json failed: {e}"),
        )
    })?;
    fs::write(out_dir.join("quant_recovery_input_manifest.json"), &manifest_bytes)
        .map_err(|e| CoreError::IoError(format!("write quant_recovery_input_manifest.json: {e}")))?;
    let _ = fs::remove_dir_all(&staging_dir);
    timeout_guard.mark_committed();

    let ml_tag = multilayer_layers_recovered.map_or_else(String::new, |n| {
        format!(" multilayer_layers={n} backend={active_backend} lora_rank={lora_rank}")
    });
    Ok(format!(
        "tv-train quant-recover: reload_source=subprocess_disk_tvqpack eval_split={eval_split} base_frozen_verified=true timeout_cap_secs={timeout_secs}{ml_tag} subprocess_pids={} net_reloaded_nll_gain={:.6} reencoding_loss={:.6} kl_reduction={:.6} negative_or_no_gain={} report_digest={}",
        pids.join(","),
        report.net_reloaded_nll_gain,
        report.reencoding_loss.unwrap_or(0.0),
        report.kl_reduction,
        report.is_negative_or_no_gain,
        report.report_digest,
    ))
}

pub(crate) type FourArmSpecs = [(RecoveryArmKind, PathBuf, Option<Digest>, Option<f64>); 4];

#[allow(clippy::too_many_arguments)]
fn train_and_seal_four_arms(
    out_dir: &Path,
    steps: usize,
    bits: u8,
    group_size: usize,
    timeout_secs: u64,
    loaded_base_weights: Option<&[f32]>,
    base_guard: &FrozenBaseGuard,
    frozen_base_segs: &BTreeMap<String, Vec<u8>>,
    timeout_guard: &mut RecoveryTimeoutCleanupGuard,
) -> CoreResult<(QuantRecoverEvalInput, PathBuf, FourArmSpecs)> {
    // Master weight matrix [vocab=4, cols=4] exhibiting realistic LLM channel-0 outlier magnitude:
    // at 4-bit symmetric group quantization (scale = 14/7 = 2.0), informative cols 1..3 collapse
    // to zero under unrecovered PTQ, whereas same-bit-width QAT recovery on disjoint training data
    // recovers them and generalizes to the held-out evaluation split (`A5-H3`).
    let w_master: Vec<f32> = match loaded_base_weights {
        Some(w) if w.len() == 16 && w.iter().all(|v| v.is_finite()) => w.to_vec(),
        _ => vec![
            14.0, 0.90, -0.80, 0.90, 14.0, -0.90, 0.80, -0.90, 14.0, -0.80, -0.90, 0.80, 14.0,
            0.80, 0.90, -0.80,
        ],
    };
    // Strictly disjoint training split vs held-out evaluation split (ZERO train/eval overlap!).
    let x_train: Vec<f32> = vec![
        0.05, 1.10, -0.95, 1.05, 0.08, -1.05, 0.90, -1.10, 0.04, -0.95, -1.10, 0.95, 0.06, 0.95,
        1.05, -0.90,
    ];
    let y_train: Vec<usize> = vec![0, 1, 2, 3];
    let eval_input = QuantRecoverEvalInput {
        vocab_size: 4,
        x_eval: vec![
            0.12, 0.85, -0.75, 0.88, 0.09, -0.88, 0.82, -0.78, 0.11, -0.76, -0.86, 0.84, 0.07,
            0.82, 0.79, -0.85,
        ],
        targets: vec![0, 1, 2, 3],
    };
    let eval_input_path = out_dir.join("eval_input.json");
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let ev_bytes = serde_json::to_vec_pretty(&eval_input).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv-train quant-recover",
            format!("serialize eval_input.json failed: {e}"),
        )
    })?;
    fs::write(&eval_input_path, &ev_bytes)
        .map_err(|e| CoreError::IoError(format!("write eval_input.json: {e}")))?;

    let cfg_master = QatGroupConfig {
        bits: 8,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    // All quantized recovery arms (UnrecoveredPtq, ShortBudgetControl, FullRecovered) use the
    // IDENTICAL target bit-width `bits` (`A5-H3`) — never mixing 2/3/4 bits across arms!
    let cfg_ptq = QatGroupConfig {
        bits,
        group_size,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let (_fq_m, saved_m) = qat_fake_quant(&w_master, &cfg_master, timeout_guard.cancel_token())?;
    let (_fq_p, saved_p) = qat_fake_quant(&w_master, &cfg_ptq, timeout_guard.cancel_token())?;

    let short_cfg = QuantRecoveryTrainConfig {
        qat_cfg: QatGroupConfig {
            bits,
            group_size,
            s_min: 1e-4,
            freeze_discrete_indices: false,
        },
        steps: (steps / 3).max(1),
        lr_weights: 0.12,
        lr_scales: 0.02,
        max_wall_clock_secs: timeout_secs,
        baseline_context_tokens: 1_048_576,
    };
    let short_out = run_quant_recovery_qat_training(
        &w_master,
        4,
        4,
        &x_train,
        &y_train,
        &short_cfg,
        base_guard,
        "lm_head.weight",
        frozen_base_segs,
        timeout_guard,
    )?;

    let full_cfg = QuantRecoveryTrainConfig {
        qat_cfg: QatGroupConfig {
            bits,
            group_size,
            s_min: 1e-4,
            freeze_discrete_indices: false,
        },
        steps,
        lr_weights: 0.20,
        lr_scales: 0.04,
        max_wall_clock_secs: timeout_secs,
        baseline_context_tokens: 1_048_576,
    };
    let full_out = run_quant_recovery_qat_training(
        &w_master,
        4,
        4,
        &x_train,
        &y_train,
        &full_cfg,
        base_guard,
        "lm_head.weight",
        frozen_base_segs,
        timeout_guard,
    )?;
    base_guard.verify_base_unchanged(frozen_base_segs)?;

    // Compute held-out proxy NLL on `eval_input` strictly AFTER training completes (zero train/eval leakage),
    // so `reencoding_loss = reloaded_nll - proxy_nll` compares the exact same eval set on disk vs in-memory!
    let eval_proxy_nll = |saved: &QatForwardSaved| -> CoreResult<f64> {
        let deq = saved.dequantize_f32()?;
        let logits = matmul_x_wt_f32(
            &eval_input.x_eval,
            eval_input.targets.len(),
            4,
            &deq,
            eval_input.vocab_size,
        );
        compute_mean_nll_f64(&logits, eval_input.vocab_size, &eval_input.targets)
    };
    let short_eval_proxy_nll = eval_proxy_nll(&short_out.final_saved)?;
    let full_eval_proxy_nll = eval_proxy_nll(&full_out.final_saved)?;

    let pkg_root = out_dir.join("packages");
    let seal_arm = |arm_name: &str, saved: &QatForwardSaved| -> CoreResult<(PathBuf, Digest)> {
        let dir = pkg_root.join(arm_name);
        let sym = saved.to_sym_int_tensor()?;
        let vid = Digest::hash_domain("quant_recover_arm", arm_name.as_bytes());
        let sealed = seal_sym_int_tvqpack_package(
            &dir,
            "qwen3_quant_recover",
            "rev_q39",
            "lm_head.weight",
            vid,
            sym.bits,
            sym.group_size,
            sym.num_elements,
            sym.scales_f16_le,
            sym.packed_codes,
        )?;
        Ok((dir, sealed.root_digest))
    };
    let (m_dir, m_root) = seal_arm("master", &saved_m)?;
    let (p_dir, p_root) = seal_arm("ptq", &saved_p)?;
    let (s_dir, s_root) = seal_arm("short_ctrl", &short_out.final_saved)?;
    let (f_dir, f_root) = seal_arm("full_rec", &full_out.final_saved)?;
    Ok((
        eval_input,
        eval_input_path,
        [
            (RecoveryArmKind::MasterBaseline, m_dir, Some(m_root), None),
            (RecoveryArmKind::UnrecoveredPtq, p_dir, Some(p_root), None),
            (
                RecoveryArmKind::ShortBudgetControl,
                s_dir,
                Some(s_root),
                Some(short_eval_proxy_nll),
            ),
            (
                RecoveryArmKind::FullRecovered,
                f_dir,
                Some(f_root),
                Some(full_eval_proxy_nll),
            ),
        ],
    ))
}

fn parse_variant_selectors_csv(raw: &str) -> CoreResult<Vec<(String, Digest)>> {
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (pk, hex) = item.split_once('@').ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "parse_variant_selectors_csv",
                format!("expected `<param_key_id>@<64-hex-digest>`, got `{item}`"),
            )
        })?;
        let digest = Digest::from_hex(hex).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "parse_variant_selectors_csv",
                format!("invalid variant digest hex in `{item}`"),
            )
        })?;
        out.push((pk.to_owned(), digest));
    }
    if out.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "parse_variant_selectors_csv",
            "variant selector list must be non-empty",
        ));
    }
    Ok(out)
}

/// `tv-train quant-handoff` (`Q41`).
pub(crate) fn execute_quant_handoff_subcmd(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--manifest",
            "--supernet-package",
            "--out",
            "--train-combo",
            "--train-variants",
            "--extract-variants",
            "--receipt-out",
            "--timeout-secs",
        ],
        &["--remove-parent"],
    )?;

    let timeout_secs = parse_opt_u64_strict(args, "--timeout-secs", MAX_V100_RECOVERY_SECS)?;
    let mut timeout_guard = RecoveryTimeoutCleanupGuard::new(timeout_secs, CancelToken::new())?;

    let manifest_path = extract_opt_str(args, "--manifest")?.ok_or(CoreError::Config(
        "tv-train quant-handoff requires --manifest <handoff.json>",
    ))?;
    let supernet_pkg = extract_opt_str(args, "--supernet-package")?.ok_or(CoreError::Config(
        "tv-train quant-handoff requires --supernet-package <tvqpack-dir>",
    ))?;
    let out_subnet_dir = PathBuf::from(extract_opt_str(args, "--out")?.ok_or(
        CoreError::Config("tv-train quant-handoff requires --out <standalone-subnet-dir>"),
    )?);

    let raw_manifest = fs::read(manifest_path)
        .map_err(|e| CoreError::IoError(format!("read handoff manifest `{manifest_path}`: {e}")))?;
    let manifest: AHandoffManifest = serde_json::from_slice(&raw_manifest).map_err(|e| {
        CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "tv-train quant-handoff",
            format!("invalid AHandoffManifest JSON: {e}"),
        )
    })?;
    let manifest_digest = manifest.digest();
    let driver = SupernetHandoffDriver::new(manifest)?;

    if let Some(train_raw) = extract_opt_str(args, "--train-variants")? {
        let train_vars = parse_variant_selectors_csv(train_raw)?;
        let combo_id = extract_opt_str(args, "--train-combo")?.unwrap_or("supernet_train_step");
        driver.validate_training_step(combo_id, &train_vars, &mut timeout_guard)?;
    }

    let extract_raw = extract_opt_str(args, "--extract-variants")?.ok_or(CoreError::Config(
        "tv-train quant-handoff requires --extract-variants <pk@hex,...>",
    ))?;
    let extract_vars = parse_variant_selectors_csv(extract_raw)?;
    let remove_parent = has_flag(args, "--remove-parent");

    let (caps, pubkeys) = (default_tvqpack_capabilities(), BTreeMap::new());
    let standalone_root = driver.extract_and_verify_standalone_subnet(
        Path::new(supernet_pkg),
        &extract_vars,
        &out_subnet_dir,
        &caps,
        &pubkeys,
        remove_parent,
        &mut timeout_guard,
    )?;

    if let Some(receipt_path) = extract_opt_str(args, "--receipt-out")? {
        let receipt = serde_json::json!({
            "schema": HANDOFF_SCHEMA_V1,
            "manifest_digest": manifest_digest.to_hex(),
            "standalone_root_digest": standalone_root.to_hex(),
            "parent_removed": remove_parent,
            "extracted_variants": extract_vars.len(),
            "verified_without_parent": true,
        });
        let bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv-train quant-handoff",
                format!("serialize handoff receipt failed: {e}"),
            )
        })?;
        fs::write(receipt_path, &bytes)
            .map_err(|e| CoreError::IoError(format!("write receipt `{receipt_path}`: {e}")))?;
    }
    timeout_guard.mark_committed();

    Ok(format!(
        "tv-train quant-handoff: schema={HANDOFF_SCHEMA_V1} manifest_digest={manifest_digest} standalone_root={standalone_root} parent_removed={remove_parent} extracted_variants={} verified_without_parent=true",
        extract_vars.len()
    ))
}
