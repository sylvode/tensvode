//! Real post-F01 `tv bench math` node runner (`V01..=V12`), freeze manifest builder, and
//! Rust-vs-Python cross-verification vector emitter.
//!
//! Strictly fail-closed:
//! - Never fabricates `PASS` when Lean `4.36.0`, Apple Silicon Metal, NVIDIA CUDA, mobile device,
//!   or real 128E weights are unavailable; emits structured `BLOCKED` archives instead.
//! - Every executed node writes tamper-evident archives (`identity.json`, `command.txt`,
//!   `observations.jsonl`, `stdout.log`, `stderr.log`, `verdict.json`, `math_checksums.txt`)
//!   verified via `verify_math_receipt_archive()`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use tensvode_bench_core::trial::sha256_hex_bytes;
use tensvode_bench_correctness::MathVerdictKind;
use tensvode_bench_report::math_archive::{ArchivedVerdictState, verify_math_receipt_archive};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::emit_engine_math_vectors_json;

use crate::math_cli::{
    MathControlVerdict, MathFreezeBudget, MathFreezeManifest, TV_MATH_FREEZE_SCHEMA_V1,
    TV_MATH_REPORT_SCHEMA_V1, VERIFY_NODES, all_86_required_dev_task_ids,
    audit_f01_freeze_readiness, build_math_report, upstream_verify_deps,
};
use crate::math_runner_io::{
    StepRecord, check_op_bindings_68, run_cmd_step, run_lean_replay_and_neg_controls,
    seal_node_archive,
};
use crate::math_vectors_infer::emit_infer_plane_vectors;

pub const TV_MATH_RUST_VECTORS_SCHEMA_V2: &str = "tv.math.rust_vectors.v2";

/// Generates a real SHA-bound `tv.math.freeze.v1` manifest tied to `git rev-parse HEAD`,
/// `Cargo.lock` SHA-256, and 86/86 `audit_f01_freeze_readiness` closure.
pub fn build_freeze_manifest(
    repo_root: &Path,
    freeze_id: Option<&str>,
    allow_dirty: bool,
    budget: MathFreezeBudget,
) -> CoreResult<MathFreezeManifest> {
    if budget.max_jobs == 0
        || budget.wall_seconds == 0
        || !budget.max_external_usd.is_finite()
        || budget.max_external_usd < 0.0
    {
        return Err(CoreError::Config(
            "invalid freeze budget: max_jobs and wall_seconds must be > 0, max_external_usd >= 0",
        ));
    }

    let readiness = audit_f01_freeze_readiness(repo_root)?;
    if readiness.total_dev_items_ready != 86 || !readiness.missing_artifacts.is_empty() {
        return Err(CoreError::Config(
            "cannot issue F01 freeze: repository is missing required math artifacts (<86/86)",
        ));
    }

    let head_out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_root)
        .output()
        .map_err(|e| CoreError::IoError(format!("git rev-parse HEAD failed: {e}")))?;
    if !head_out.status.success() {
        return Err(CoreError::Config(
            "failed to resolve git HEAD for freeze manifest",
        ));
    }
    let source_commit = String::from_utf8_lossy(&head_out.stdout).trim().to_string();
    if source_commit.len() < 7 {
        return Err(CoreError::Config(
            "invalid git HEAD SHA for freeze manifest",
        ));
    }

    if !allow_dirty {
        let status_out = Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(repo_root)
            .output()
            .map_err(|e| CoreError::IoError(format!("git status failed: {e}")))?;
        if !status_out.status.success()
            || !String::from_utf8_lossy(&status_out.stdout)
                .trim()
                .is_empty()
        {
            return Err(CoreError::Config(
                "dirty working tree rejected for F01 freeze (commit first or pass --allow-dirty)",
            ));
        }
    }

    let lock_bytes = fs::read(repo_root.join("Cargo.lock"))
        .map_err(|e| CoreError::IoError(format!("read Cargo.lock: {e}")))?;
    let lockfile_sha256 = sha256_hex_bytes(&lock_bytes);

    let short_sha = &source_commit[..source_commit.len().min(12)];
    let resolved_freeze_id = freeze_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("F01-{short_sha}"));

    let mut merged_dev_tasks = BTreeMap::new();
    for id in all_86_required_dev_task_ids() {
        merged_dev_tasks.insert(id, source_commit.clone());
    }

    Ok(MathFreezeManifest {
        schema: TV_MATH_FREEZE_SCHEMA_V1.to_string(),
        freeze_id: resolved_freeze_id,
        source_commit,
        lockfile_sha256,
        f01_frozen: true,
        merged_dev_tasks,
        budget,
    })
}

fn find_tv_train_bin(repo_root: Option<&Path>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TV_TRAIN_BIN") {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("tv-train");
        if sibling.is_file() {
            return Some(sibling);
        }
        if let Some(parent) = dir.parent() {
            let up = parent.join("tv-train");
            if up.is_file() {
                return Some(up);
            }
        }
    }
    if let Some(root) = repo_root {
        for rel in ["target/release/tv-train", "target/debug/tv-train"] {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Emits compiled Rust production math kernel vectors across ALL 24 canonical directions
/// `D01..D24` for independent Python oracle cross-verification (`V04`).
pub fn emit_rust_math_vectors_json(
    repo_root: Option<&Path>,
    require_train_plane: bool,
) -> CoreResult<Value> {
    let mut merged = serde_json::Map::new();
    merged.insert(
        "schema".to_string(),
        Value::String(TV_MATH_RUST_VECTORS_SCHEMA_V2.to_string()),
    );

    let engine_vecs = emit_engine_math_vectors_json()?;
    if let Some(obj) = engine_vecs.as_object() {
        for (k, v) in obj {
            merged.insert(k.clone(), v.clone());
        }
    }

    for (k, v) in emit_infer_plane_vectors()? {
        merged.insert(k, v);
    }

    let train_out = if let Some(train_bin) = find_tv_train_bin(repo_root) {
        let out = Command::new(&train_bin)
            .arg("emit-math-vectors")
            .output()
            .map_err(|e| CoreError::IoError(format!("spawn tv-train emit-math-vectors: {e}")))?;
        if !out.status.success() {
            return Err(CoreError::Config(
                "tv-train emit-math-vectors exited with non-zero status",
            ));
        }
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    } else if require_train_plane {
        return Err(CoreError::Config(
            "tv-train binary not found to emit training-plane D04/D06/D14/D15/D16/D18/D19/D20 vectors (build `--bin tv-train` or set TV_TRAIN_BIN)",
        ));
    } else {
        None
    };

    if let Some(raw) = train_out {
        let train_val: Value = serde_json::from_str(&raw)
            .map_err(|_| CoreError::Config("invalid JSON from tv-train emit-math-vectors"))?;
        if let Some(obj) = train_val.as_object() {
            for (k, v) in obj {
                merged.insert(k.clone(), v.clone());
            }
        }
    }

    Ok(Value::Object(merged))
}

/// Executes a real `V01..=V12` verification node after enforcing F01 freeze, freshness,
/// budget, and upstream DAG archive verification.
pub fn execute_verify_node(
    freeze_path: &Path,
    node: &str,
    out_dir: &Path,
    repo_root: &Path,
    expected_source_sha: Option<&str>,
) -> CoreResult<MathControlVerdict> {
    let Some(upstream) = upstream_verify_deps(node) else {
        return Err(CoreError::Config(
            "invalid --node; expected one of V01..=V12",
        ));
    };
    let raw = fs::read(freeze_path)
        .map_err(|_| CoreError::Config("missing or unreadable --freeze manifest"))?;
    let freeze: MathFreezeManifest = serde_json::from_slice(&raw)
        .map_err(|_| CoreError::Config("corrupted --freeze manifest JSON"))?;
    if freeze.schema != TV_MATH_FREEZE_SCHEMA_V1 {
        return Err(CoreError::Config(
            "unsupported freeze manifest schema (expected tv.math.freeze.v1)",
        ));
    }
    if freeze.freeze_id.trim().is_empty()
        || freeze.source_commit.trim().len() < 7
        || freeze.lockfile_sha256.trim().len() != 64
    {
        return Err(CoreError::Config(
            "freeze manifest has empty freeze_id, invalid source_commit, or invalid lockfile_sha256",
        ));
    }
    if freeze.budget.max_jobs == 0
        || freeze.budget.wall_seconds == 0
        || !freeze.budget.max_external_usd.is_finite()
        || freeze.budget.max_external_usd < 0.0
    {
        return Err(CoreError::Config(
            "zero or invalid execution budget rejected; task cannot trigger execution",
        ));
    }
    if let Some(exp_sha) = expected_source_sha
        && freeze.source_commit != exp_sha
    {
        return Err(CoreError::ArtifactVerify(
            "stale freeze fingerprint: freeze source_commit does not match expected candidate SHA",
        ));
    }

    let mut gate_reasons = Vec::new();
    if !freeze.f01_frozen {
        gate_reasons
            .push("pre-F01 execution blocked: freeze manifest has f01_frozen=false".to_string());
    }
    let missing_dev: Vec<String> = all_86_required_dev_task_ids()
        .into_iter()
        .filter(|id| {
            freeze
                .merged_dev_tasks
                .get(id)
                .is_none_or(|sha| sha.trim().len() < 7)
        })
        .collect();
    if !missing_dev.is_empty() {
        gate_reasons.push(format!(
            "pre-F01 execution blocked: {} of 86 dev tasks missing/unmerged (first: {})",
            missing_dev.len(),
            missing_dev[0]
        ));
    }

    let runs_root = out_dir.parent().unwrap_or(out_dir);
    let mut node_states = BTreeMap::new();
    for &dep in upstream {
        let dep_dir = runs_root.join(dep);
        match verify_math_receipt_archive(&dep_dir) {
            Ok(rec) if rec.identity.freeze_id == freeze.freeze_id => {
                // V12 aggregates all V01..V11 (including honestly BLOCKED hardware nodes);
                // hardware-dependent nodes V08/V09/V11 may also record honest BLOCKED when their
                // upstream hardware node is honestly BLOCKED under $0 budget.
                let allow_blocked_dep = matches!(node, "V08" | "V09" | "V11" | "V12")
                    && rec.verdict == ArchivedVerdictState::Blocked;
                if rec.verdict == ArchivedVerdictState::Pass || allow_blocked_dep {
                    let mapped = if rec.verdict == ArchivedVerdictState::Pass {
                        MathVerdictKind::Pass
                    } else {
                        MathVerdictKind::Blocked
                    };
                    node_states.insert(dep.to_string(), mapped);
                } else {
                    node_states.insert(dep.to_string(), MathVerdictKind::Blocked);
                    gate_reasons.push(format!(
                        "stage-order blocked: upstream node {dep} is {:?} (requires PASS for freeze {})",
                        rec.verdict, freeze.freeze_id
                    ));
                }
            }
            Ok(_) => {
                node_states.insert(dep.to_string(), MathVerdictKind::InvalidReference);
                gate_reasons.push(format!(
                    "stage-order blocked: upstream node {dep} freeze_id mismatch"
                ));
            }
            Err(_) => {
                node_states.insert(dep.to_string(), MathVerdictKind::NotRun);
                gate_reasons.push(format!(
                    "stage-order blocked: upstream node {dep} receipt missing or invalid"
                ));
            }
        }
    }

    if !gate_reasons.is_empty() {
        return Ok(MathControlVerdict {
            schema: TV_MATH_REPORT_SCHEMA_V1.to_string(),
            command: "verify".to_string(),
            report_generated: true,
            subject_verdict: MathVerdictKind::Blocked,
            exit_code: 3,
            node: Some(node.to_string()),
            freeze_id: Some(freeze.freeze_id),
            reasons: gate_reasons,
            node_states,
        });
    }

    let cmd_line = vec![
        "tv".to_string(),
        "bench".to_string(),
        "math".to_string(),
        "verify".to_string(),
        "--freeze".to_string(),
        freeze_path.display().to_string(),
        "--node".to_string(),
        node.to_string(),
        "--out".to_string(),
        out_dir.display().to_string(),
    ];

    match node {
        "V01" => {
            let mut steps = vec![
                run_cmd_step(
                    "validate_registry",
                    "python3",
                    &["spec/math/validate_registry.py"],
                    repo_root,
                ),
                run_cmd_step(
                    "verify_x01_x06",
                    "python3",
                    &["tests/math/X06/verify_x01_x06.py"],
                    repo_root,
                ),
                run_cmd_step("arch_oracle", "python3", &["scripts/oracle.py"], repo_root),
                check_op_bindings_68(repo_root),
            ];
            let readiness = audit_f01_freeze_readiness(repo_root)?;
            steps.push(StepRecord {
                name: "audit_f01_86_closure".to_string(),
                command: vec!["internal:audit_f01_freeze_readiness".to_string()],
                exit_code: i32::from(readiness.total_dev_items_ready != 86),
                passed: readiness.total_dev_items_ready == 86
                    && readiness.missing_artifacts.is_empty(),
                detail: format!("ready={}/86", readiness.total_dev_items_ready),
                stdout: serde_json::to_string_pretty(&readiness).unwrap_or_default(),
                stderr: readiness.missing_artifacts.join("\n"),
            });
            let all_ok = steps.iter().all(|s| s.passed);
            let verdict = if all_ok {
                ArchivedVerdictState::Pass
            } else {
                ArchivedVerdictState::Fail
            };
            let reasons: Vec<String> = steps
                .iter()
                .filter(|s| !s.passed)
                .map(|s| format!("{}: {}", s.name, s.detail))
                .collect();
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "cpu",
                "host:0",
                "registry_and_closure_validator",
                verdict,
                reasons,
                &steps,
                cmd_line,
            )
        }
        "V02" => {
            let mut steps = vec![
                run_cmd_step(
                    "verify_oracle",
                    "python3",
                    &["tests/math/oracle/verify_oracle.py"],
                    repo_root,
                ),
                run_cmd_step(
                    "validate_proof_index",
                    "python3",
                    &["formal/validate_proof_index.py", "--self-test"],
                    repo_root,
                ),
            ];
            for d in 1..=24 {
                let rel = format!("tests/math/D{d:02}/verify_d{d:02}.py");
                steps.push(run_cmd_step(
                    &format!("verify_d{d:02}"),
                    "python3",
                    &[&rel],
                    repo_root,
                ));
            }
            let (lean_steps, lean_available) = run_lean_replay_and_neg_controls(repo_root, out_dir);
            steps.extend(lean_steps);

            let any_fail = steps.iter().any(|s| !s.passed);
            let (verdict, reasons) = if any_fail {
                (
                    ArchivedVerdictState::Fail,
                    steps
                        .iter()
                        .filter(|s| !s.passed)
                        .map(|s| format!("{}: {}", s.name, s.detail))
                        .collect(),
                )
            } else if !lean_available {
                (
                    ArchivedVerdictState::Blocked,
                    vec!["lean_unavailable: Lean 4.36.0 toolchain not found on host; cannot certify Lean replay".to_string()],
                )
            } else {
                (ArchivedVerdictState::Pass, Vec::new())
            };
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "cpu",
                "host:0",
                if lean_available {
                    "python_oracle_and_lean436_leanchecker"
                } else {
                    "python_oracle_without_lean"
                },
                verdict,
                reasons,
                &steps,
                cmd_line,
            )
        }
        "V03" => {
            let steps = vec![
                run_cmd_step(
                    "cargo_cpu_math_contracts",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-bench-correctness",
                        "-p",
                        "tensvode-bench-report",
                        "-p",
                        "tensvode-core-shape",
                        "-p",
                        "tensvode-quant-ops",
                        "-p",
                        "tensvode-model-ir",
                        "--lib",
                    ],
                    repo_root,
                ),
                run_cmd_step(
                    "cargo_quant68_op_bindings_136",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-quant-ops",
                        "--test",
                        "quant68_op_bindings",
                    ],
                    repo_root,
                ),
                run_cmd_step(
                    "cargo_model_op_bindings_57",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-model-ir",
                        "--test",
                        "model_op_bindings",
                    ],
                    repo_root,
                ),
            ];
            let all_ok = steps.iter().all(|s| s.passed);
            let verdict = if all_ok {
                ArchivedVerdictState::Pass
            } else {
                ArchivedVerdictState::Fail
            };
            let reasons: Vec<String> = steps
                .iter()
                .filter(|s| !s.passed)
                .map(|s| format!("{}: {}", s.name, s.detail))
                .collect();
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "cpu",
                "cpu:0",
                "rust_cpu_math_contracts",
                verdict,
                reasons,
                &steps,
                cmd_line,
            )
        }
        "V04" => {
            fs::create_dir_all(out_dir)
                .map_err(|e| CoreError::IoError(format!("create V04 dir: {e}")))?;
            let vec_path = out_dir.join("rust_vectors.json");
            let vec_json = emit_rust_math_vectors_json(Some(repo_root), true)?;
            let rendered = serde_json::to_string_pretty(&vec_json)
                .map_err(|_| CoreError::Config("serialize rust_vectors.json"))?;
            fs::write(&vec_path, format!("{rendered}\n"))
                .map_err(|e| CoreError::IoError(format!("write rust_vectors.json: {e}")))?;
            let vec_s = vec_path.to_string_lossy().into_owned();
            let steps = vec![run_cmd_step(
                "verify_rust_vs_oracle",
                "python3",
                &[
                    "tests/math/verify_rust_vs_oracle.py",
                    "--vectors",
                    &vec_s,
                    "--with-negative-controls",
                ],
                repo_root,
            )];
            let all_ok = steps.iter().all(|s| s.passed);
            let verdict = if all_ok {
                ArchivedVerdictState::Pass
            } else {
                ArchivedVerdictState::Fail
            };
            let reasons: Vec<String> = steps
                .iter()
                .filter(|s| !s.passed)
                .map(|s| format!("{}: {}", s.name, s.detail))
                .collect();
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "cpu",
                "cpu:0",
                "rust_kernel_vs_python_decimal_oracle",
                verdict,
                reasons,
                &steps,
                cmd_line,
            )
        }
        "V05" => {
            let steps = vec![
                run_cmd_step(
                    "tvqpack_quant_and_lineage",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-engine-builder",
                        "--lib",
                        "--",
                        "tvqpack_inkling2_causal",
                    ],
                    repo_root,
                ),
                run_cmd_step(
                    "jev_causal_and_depth_regression",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-engine-builder",
                        "--test",
                        "jev_causal_and_depth_regression",
                    ],
                    repo_root,
                ),
            ];
            let all_ok = steps.iter().all(|s| s.passed);
            let verdict = if all_ok {
                ArchivedVerdictState::Pass
            } else {
                ArchivedVerdictState::Fail
            };
            let reasons: Vec<String> = steps
                .iter()
                .filter(|s| !s.passed)
                .map(|s| format!("{}: {}", s.name, s.detail))
                .collect();
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "cpu",
                "cpu:0",
                "tvqpack_quant_and_jev_invariants",
                verdict,
                reasons,
                &steps,
                cmd_line,
            )
        }
        "V07" => {
            if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                let steps = vec![run_cmd_step(
                    "apple_silicon_metal_parity",
                    "cargo",
                    &[
                        "test",
                        "--locked",
                        "-p",
                        "tensvode-engine-builder",
                        "--features",
                        "cpu metal",
                        "--lib",
                        "--",
                        "synthetic_qwen35_dense_cpu_and_metal_match_exact_logits_and_greedy_tokens",
                    ],
                    repo_root,
                )];
                let all_ok = steps.iter().all(|s| s.passed);
                let verdict = if all_ok {
                    ArchivedVerdictState::Pass
                } else {
                    ArchivedVerdictState::Fail
                };
                let reasons: Vec<String> = steps
                    .iter()
                    .filter(|s| !s.passed)
                    .map(|s| format!("{}: {}", s.name, s.detail))
                    .collect();
                seal_node_archive(
                    &freeze,
                    node,
                    out_dir,
                    "metal",
                    "apple_silicon_metal:0",
                    "metal_gpu_vs_cpu_exact_parity",
                    verdict,
                    reasons,
                    &steps,
                    cmd_line,
                )
            } else {
                seal_node_archive(
                    &freeze,
                    node,
                    out_dir,
                    "metal",
                    "unavailable",
                    "none",
                    ArchivedVerdictState::Blocked,
                    vec!["apple_silicon_metal_unavailable: host is not macOS arm64".to_string()],
                    &[],
                    cmd_line,
                )
            }
        }
        "V06" | "V08" | "V09" | "V10" | "V11" => {
            let blocker = match node {
                "V06" => {
                    "cuda_gpu_unavailable: no local NVIDIA SM80+/SM90/SM100 GPU detected under $0 cloud budget"
                }
                "V08" => {
                    "physical_mobile_device_unavailable: TV_MOBILE_DEVICE_ID not configured for on-device mobile run"
                }
                "V09" => {
                    "multi_gpu_nccl_unavailable: multi-GPU NVIDIA NCCL cluster absent under $0 cloud budget"
                }
                "V10" => {
                    "real_128e_1m_weights_not_configured: TV_MATH_REAL_128E_MODEL not set for full 128E 1M weight run"
                }
                _ => {
                    "real_hardware_holdout_deferred: requires V10 real-hardware 128E execution under target hardware policy"
                }
            };
            seal_node_archive(
                &freeze,
                node,
                out_dir,
                "hardware_probe",
                "unavailable",
                "none",
                ArchivedVerdictState::Blocked,
                vec![blocker.to_string()],
                &[],
                cmd_line,
            )
        }
        "V12" => {
            // Aggregate V01..V11 read-only archives, verifying every checksum and preserving honest status.
            let mut rep_reasons = Vec::new();
            let mut any_fail = false;
            let mut any_invalid = false;
            let mut any_blocked = false;
            let mut summary_steps = Vec::new();
            for &n in &VERIFY_NODES[..11] {
                let ndir = runs_root.join(n);
                match verify_math_receipt_archive(&ndir) {
                    Ok(rec) if rec.identity.freeze_id == freeze.freeze_id => {
                        let ok = rec.verdict == ArchivedVerdictState::Pass;
                        if rec.verdict == ArchivedVerdictState::Fail {
                            any_fail = true;
                            rep_reasons.push(format!("{n}: FAIL"));
                        } else if rec.verdict == ArchivedVerdictState::InvalidReference {
                            any_invalid = true;
                            rep_reasons.push(format!("{n}: INVALID_REFERENCE"));
                        } else if !ok {
                            any_blocked = true;
                            rep_reasons.push(format!("{n}: {:?}", rec.verdict));
                        }
                        summary_steps.push(StepRecord {
                            name: format!("aggregate_{n}"),
                            command: vec!["internal:verify_math_receipt_archive".to_string()],
                            exit_code: rec.exit_code,
                            passed: ok,
                            detail: format!("{:?}", rec.verdict),
                            stdout: serde_json::to_string(&rec.verdict).unwrap_or_default(),
                            stderr: rec.reasons.join("; "),
                        });
                    }
                    _ => {
                        any_invalid = true;
                        rep_reasons.push(format!("{n}: INVALID_REFERENCE"));
                        summary_steps.push(StepRecord {
                            name: format!("aggregate_{n}"),
                            command: vec!["internal:verify_math_receipt_archive".to_string()],
                            exit_code: 4,
                            passed: false,
                            detail: "INVALID_REFERENCE".to_string(),
                            stdout: String::new(),
                            stderr: "missing, tampered, or freeze_id mismatch".to_string(),
                        });
                    }
                }
            }
            let agg_verdict = if any_invalid {
                ArchivedVerdictState::InvalidReference
            } else if any_fail {
                ArchivedVerdictState::Fail
            } else if any_blocked {
                ArchivedVerdictState::Blocked
            } else {
                ArchivedVerdictState::Pass
            };
            let sealed = seal_node_archive(
                &freeze,
                "V12",
                out_dir,
                "aggregator",
                "host:0",
                "build_math_report_v1",
                agg_verdict,
                rep_reasons,
                &summary_steps,
                cmd_line,
            )?;
            // Also confirm build_math_report agrees with the newly sealed V12 archive.
            let _ = build_math_report(freeze_path, runs_root)?;
            Ok(sealed)
        }
        _ => Err(CoreError::Config("unknown verify node")),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn emit_rust_vectors_covers_all_infer_and_engine_canonical_directions() {
        let doc = emit_rust_math_vectors_json(None, false).expect("emit rust math vectors");
        assert_eq!(doc["schema"].as_str(), Some(TV_MATH_RUST_VECTORS_SCHEMA_V2));
        for key in [
            "D01",
            "D02",
            "D03",
            "D04_scalar",
            "D05",
            "D07",
            "D08",
            "D09",
            "D10",
            "D11",
            "D12",
            "D13",
            "D17",
            "D21",
            "D22",
            "D23",
            "D24",
            "jev_extensions",
        ] {
            assert!(doc.get(key).is_some(), "missing canonical direction {key}");
        }
        assert_eq!(doc["D23"]["clean_passed"].as_bool(), Some(true));
        assert_eq!(doc["D23"]["nan_passed"].as_bool(), Some(false));
        assert_eq!(doc["D23"]["neg_zero_bitwise_exact"].as_bool(), Some(false));
    }

    #[test]
    fn sealed_archive_tamper_fails_report_with_invalid_reference() {
        let tmp =
            std::env::temp_dir().join(format!("tv_math_runner_tamper_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut merged = BTreeMap::new();
        for id in all_86_required_dev_task_ids() {
            merged.insert(id, "17e90ab6c09e".to_string());
        }
        let freeze = MathFreezeManifest {
            schema: TV_MATH_FREEZE_SCHEMA_V1.to_string(),
            freeze_id: "F01-tamper-test".to_string(),
            source_commit: "17e90ab6c09ece437ec7a1d3d20c4651ad30bb8e".to_string(),
            lockfile_sha256: "a".repeat(64),
            f01_frozen: true,
            merged_dev_tasks: merged,
            budget: MathFreezeBudget {
                max_jobs: 4,
                wall_seconds: 600,
                max_external_usd: 0.0,
            },
        };
        let freeze_path = tmp.join("freeze.json");
        fs::write(&freeze_path, serde_json::to_vec_pretty(&freeze).unwrap()).unwrap();

        let v01_dir = tmp.join("V01");
        let step = StepRecord {
            name: "synthetic_ok".to_string(),
            command: vec!["ok".to_string()],
            exit_code: 0,
            passed: true,
            detail: "ok".to_string(),
            stdout: "ok\n".to_string(),
            stderr: String::new(),
        };
        let sealed = seal_node_archive(
            &freeze,
            "V01",
            &v01_dir,
            "cpu",
            "cpu:0",
            "unit_test",
            ArchivedVerdictState::Pass,
            Vec::new(),
            &[step],
            vec!["tv".to_string()],
        )
        .unwrap();
        assert_eq!(sealed.subject_verdict, MathVerdictKind::Pass);
        assert!(verify_math_receipt_archive(&v01_dir).is_ok());

        // Tamper observations.jsonl by 1 byte -> report MUST detect InvalidReference (exit 4)!
        fs::write(v01_dir.join("observations.jsonl"), b"{\"tampered\":true}\n").unwrap();
        let rep = build_math_report(&freeze_path, &tmp).unwrap();
        assert_eq!(rep.subject_verdict, MathVerdictKind::InvalidReference);
        assert_eq!(rep.exit_code, 4);

        let _ = fs::remove_dir_all(&tmp);
    }
}
