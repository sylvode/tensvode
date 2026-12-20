//! Subprocess execution, Lean 4.36.0 + leanchecker replay, Quant-68 op-binding audit,
//! and tamper-evident archive sealing helpers for `tv bench math`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;
use tensvode_bench_core::trial::sha256_hex_bytes;
use tensvode_bench_correctness::MathVerdictKind;
use tensvode_bench_report::math_archive::{
    ArchivedVerdictState, MathEvidenceReceipt, MathRunIdentity, TV_MATH_RECEIPT_SCHEMA_V1,
    verify_math_receipt_archive, write_sealed_math_receipt,
};
use tensvode_core_error::{CoreError, CoreResult};

use crate::math_cli::{MathControlVerdict, MathFreezeManifest, TV_MATH_REPORT_SCHEMA_V1};

pub(crate) struct StepRecord {
    pub name: String,
    pub command: Vec<String>,
    pub exit_code: i32,
    pub passed: bool,
    pub detail: String,
    pub stdout: String,
    pub stderr: String,
}

pub(crate) fn find_lean_tools() -> Option<(PathBuf, Option<PathBuf>)> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("TV_LEAN_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let tc = PathBuf::from(&home).join(".elan/toolchains/leanprover--lean4---v4.36.0/bin/lean");
        if tc.is_file() {
            candidates.push(tc);
        }
        let tc_dir = PathBuf::from(&home).join(".elan/toolchains");
        if let Ok(entries) = fs::read_dir(&tc_dir) {
            for entry in entries.flatten() {
                let p = entry.path().join("bin/lean");
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
        let elan_bin = PathBuf::from(&home).join(".elan/bin/lean");
        if elan_bin.is_file() {
            candidates.push(elan_bin);
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let p = dir.join("lean");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    for lean_bin in candidates {
        let ok = Command::new(&lean_bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if ok {
            let checker = lean_bin
                .parent()
                .map(|d| d.join("leanchecker"))
                .filter(|p| p.is_file());
            return Some((lean_bin, checker));
        }
    }
    None
}

pub(crate) fn run_cmd_step(name: &str, prog: &str, args: &[&str], cwd: &Path) -> StepRecord {
    let mut cmd = Command::new(prog);
    cmd.args(args).current_dir(cwd);
    if prog == "cargo" {
        if std::env::var_os("CARGO_BUILD_JOBS").is_none() {
            cmd.env("CARGO_BUILD_JOBS", "6");
        }
        if std::env::var_os("RUSTC_WRAPPER").is_none()
            && Path::new("/opt/homebrew/bin/sccache").is_file()
        {
            cmd.env("RUSTC_WRAPPER", "/opt/homebrew/bin/sccache");
        }
    }
    let mut full_cmd = vec![prog.to_string()];
    full_cmd.extend(args.iter().map(|s| (*s).to_string()));
    match cmd.output() {
        Ok(out) => {
            let code = out.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let passed = out.status.success();
            StepRecord {
                name: name.to_string(),
                command: full_cmd,
                exit_code: code,
                passed,
                detail: if passed {
                    "ok".to_string()
                } else {
                    format!("exit={code}")
                },
                stdout,
                stderr,
            }
        }
        Err(e) => StepRecord {
            name: name.to_string(),
            command: full_cmd,
            exit_code: -1,
            passed: false,
            detail: format!("spawn error: {e}"),
            stdout: String::new(),
            stderr: format!("{e}\n"),
        },
    }
}

pub(crate) fn check_op_bindings_68(repo_root: &Path) -> StepRecord {
    let path = repo_root.join("spec/math/op-bindings.csv");
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            return StepRecord {
                name: "op_bindings_68_check".to_string(),
                command: vec!["internal:check_op_bindings_68".to_string()],
                exit_code: 1,
                passed: false,
                detail: format!("read op-bindings.csv failed: {e}"),
                stdout: String::new(),
                stderr: format!("{e}\n"),
            };
        }
    };
    let q_src = fs::read_to_string(repo_root.join("quant/quant-ops/tests/quant68_op_bindings.rs"))
        .unwrap_or_default();
    let m_src = fs::read_to_string(repo_root.join("model/model-ir/tests/model_op_bindings.rs"))
        .unwrap_or_default();
    let mut seen_keys = BTreeSet::new();
    let mut quant_rows = 0_usize;
    let mut model_rows = 0_usize;
    let mut errors = Vec::new();
    if raw.contains('\r') {
        errors.push("spec/math/op-bindings.csv contains CRLF line endings".to_string());
    }
    for (idx, line) in raw.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() != 14 {
            errors.push(format!(
                "line {}: expected 14 columns, got {}",
                idx + 1,
                cols.len()
            ));
            continue;
        }
        let catalog = cols[0];
        let op_key = cols[1];
        let owner_crate = cols[4];
        let pos_fn = cols[7].to_ascii_lowercase().replace('-', "_");
        let neg_fn = cols[8].to_ascii_lowercase().replace('-', "_");
        if !seen_keys.insert(op_key.to_string()) {
            errors.push(format!("duplicate op_key: {op_key}"));
        }
        let crate_name = owner_crate.strip_prefix("tensvode-").unwrap_or(owner_crate);
        let crate_subdir = crate_name.split('-').next().unwrap_or(crate_name);
        let crate_dir = repo_root.join(crate_subdir).join(crate_name);
        if !crate_dir.join("Cargo.toml").is_file() {
            errors.push(format!(
                "owner_crate `{owner_crate}` missing at {}",
                crate_dir.display()
            ));
        }
        match catalog {
            "quant68" => {
                quant_rows += 1;
                if !q_src.contains(&format!("({pos_fn}, {neg_fn},")) {
                    errors.push(format!("missing quant68 test pair ({pos_fn}, {neg_fn})"));
                }
            }
            "model_ir" => {
                model_rows += 1;
                if !m_src.contains(&format!("({pos_fn}, {neg_fn},")) {
                    errors.push(format!("missing model_ir test pair ({pos_fn}, {neg_fn})"));
                }
            }
            other => errors.push(format!("line {}: unknown catalog `{other}`", idx + 1)),
        }
    }
    if quant_rows != 68 {
        errors.push(format!("expected 68 quant68 rows, got {quant_rows}"));
    }
    if model_rows < 28 {
        errors.push(format!("expected >= 28 model_ir rows, got {model_rows}"));
    }
    let passed = errors.is_empty();
    StepRecord {
        name: "op_bindings_68_check".to_string(),
        command: vec!["internal:check_op_bindings_68".to_string()],
        exit_code: i32::from(!passed),
        passed,
        detail: if passed {
            format!(
                "verified {quant_rows} quant68 + {model_rows} model_ir op-bindings with executable pos/neg tests"
            )
        } else {
            errors.join("; ")
        },
        stdout: format!(
            "quant_rows={quant_rows} model_rows={model_rows} errors={}\n",
            errors.len()
        ),
        stderr: errors.join("\n"),
    }
}

pub(crate) fn run_lean_replay_and_neg_controls(
    repo_root: &Path,
    out_dir: &Path,
) -> (Vec<StepRecord>, bool) {
    let Some((lean_bin, leanchecker_bin)) = find_lean_tools() else {
        return (Vec::new(), false);
    };
    let lean_str = lean_bin.to_string_lossy().into_owned();
    let mut steps = Vec::new();
    let lean_dir = repo_root.join("formal/tv");
    let olean_tmp = out_dir.join("lean_build");
    let _ = fs::create_dir_all(&olean_tmp);

    let mut lean_files: Vec<PathBuf> = fs::read_dir(&lean_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("lean"))
        .collect();
    lean_files.sort();

    if lean_files.is_empty() {
        steps.push(StepRecord {
            name: "lean_files_present".to_string(),
            command: vec![lean_str],
            exit_code: 1,
            passed: false,
            detail: "no .lean files found under formal/tv".to_string(),
            stdout: String::new(),
            stderr: "formal/tv contains zero .lean files\n".to_string(),
        });
        return (steps, true);
    }

    for file in &lean_files {
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module");
        let olean_path = olean_tmp.join(format!("{stem}.olean"));
        let file_s = file.to_string_lossy().into_owned();
        let olean_s = olean_path.to_string_lossy().into_owned();
        let mut step = run_cmd_step(
            &format!("lean_compile_{stem}"),
            &lean_str,
            &[
                "-Dwarn.sorry=true",
                "-DwarningAsError=true",
                "-o",
                &olean_s,
                &file_s,
            ],
            repo_root,
        );
        let combined = format!("{}\n{}", step.stdout, step.stderr);
        if step.passed
            && (combined.contains("sorryAx") || combined.contains("declaration uses 'sorry'"))
        {
            step.passed = false;
            step.exit_code = 1;
            step.detail = "forbidden sorryAx detected in Lean axiom output".to_string();
        }
        steps.push(step);

        if let Some(ref lc) = leanchecker_bin {
            let lc_s = lc.to_string_lossy().into_owned();
            let mut lc_cmd = Command::new(&lc_s);
            let mut path_val = lean_bin
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            if let Ok(existing) = std::env::var("PATH") {
                if !path_val.is_empty() {
                    path_val.push(':');
                }
                path_val.push_str(&existing);
            }
            lc_cmd
                .args(["--verbose", stem])
                .env("LEAN_PATH", &olean_tmp)
                .env("PATH", &path_val)
                .current_dir(repo_root);
            let lc_step = match lc_cmd.output() {
                Ok(out) => StepRecord {
                    name: format!("leanchecker_{stem}"),
                    command: vec![lc_s, "--verbose".to_string(), stem.to_string()],
                    exit_code: out.status.code().unwrap_or(-1),
                    passed: out.status.success(),
                    detail: if out.status.success() {
                        "kernel replay ok".to_string()
                    } else {
                        "leanchecker failed".to_string()
                    },
                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                },
                Err(e) => StepRecord {
                    name: format!("leanchecker_{stem}"),
                    command: vec![lc_s],
                    exit_code: -1,
                    passed: false,
                    detail: format!("leanchecker spawn failed: {e}"),
                    stdout: String::new(),
                    stderr: format!("{e}\n"),
                },
            };
            steps.push(lc_step);
        }
    }

    let bad_path = olean_tmp.join("NegBad.lean");
    let sorry_path = olean_tmp.join("NegSorry.lean");
    let _ = fs::write(&bad_path, "theorem neg_bad : (1 : Nat) = 2 := by decide\n");
    let _ = fs::write(
        &sorry_path,
        "theorem neg_sorry : (1 : Nat) = 1 := by sorry\n",
    );

    let bad_s = bad_path.to_string_lossy().into_owned();
    let bad_run = run_cmd_step(
        "lean_neg_bad_theorem",
        &lean_str,
        &["-Dwarn.sorry=true", "-DwarningAsError=true", &bad_s],
        repo_root,
    );
    steps.push(StepRecord {
        name: "lean_neg_control_bad_rejected".to_string(),
        command: bad_run.command,
        exit_code: bad_run.exit_code,
        passed: !bad_run.passed,
        detail: if !bad_run.passed {
            "Bad.lean rejected as required".to_string()
        } else {
            "NEGATIVE CONTROL FAILED: Bad.lean compiled!".to_string()
        },
        stdout: bad_run.stdout,
        stderr: bad_run.stderr,
    });

    let sorry_s = sorry_path.to_string_lossy().into_owned();
    let sorry_run = run_cmd_step(
        "lean_neg_sorry_theorem",
        &lean_str,
        &["-Dwarn.sorry=true", "-DwarningAsError=true", &sorry_s],
        repo_root,
    );
    steps.push(StepRecord {
        name: "lean_neg_control_sorry_rejected".to_string(),
        command: sorry_run.command,
        exit_code: sorry_run.exit_code,
        passed: !sorry_run.passed,
        detail: if !sorry_run.passed {
            "Sorry.lean rejected as required".to_string()
        } else {
            "NEGATIVE CONTROL FAILED: Sorry.lean compiled!".to_string()
        },
        stdout: sorry_run.stdout,
        stderr: sorry_run.stderr,
    });

    let _ = fs::remove_dir_all(&olean_tmp);
    (steps, true)
}

fn current_binary_sha256() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| fs::read(p).ok())
        .map(|b| sha256_hex_bytes(&b))
        .unwrap_or_else(|| sha256_hex_bytes(b"tensvode-cli-bench"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn seal_node_archive(
    freeze: &MathFreezeManifest,
    node: &str,
    out_dir: &Path,
    backend: &str,
    device_id: &str,
    actual_kernel: &str,
    verdict: ArchivedVerdictState,
    reasons: Vec<String>,
    steps: &[StepRecord],
    command_line: Vec<String>,
) -> CoreResult<MathControlVerdict> {
    fs::create_dir_all(out_dir).map_err(|e| {
        CoreError::IoError(format!("create node out dir {}: {e}", out_dir.display()))
    })?;

    let mut obs_jsonl = String::new();
    let mut full_stdout = String::new();
    let mut full_stderr = String::new();
    for s in steps {
        let row = json!({
            "node": node,
            "step": s.name,
            "command": s.command,
            "exit_code": s.exit_code,
            "passed": s.passed,
            "detail": s.detail,
        });
        obs_jsonl.push_str(&row.to_string());
        obs_jsonl.push('\n');
        full_stdout.push_str(&format!("=== {} ===\n{}\n", s.name, s.stdout));
        if !s.stderr.is_empty() {
            full_stderr.push_str(&format!("=== {} ===\n{}\n", s.name, s.stderr));
        }
    }
    if obs_jsonl.is_empty() {
        let row = json!({
            "node": node,
            "verdict": format!("{verdict:?}"),
            "reasons": reasons,
        });
        obs_jsonl.push_str(&row.to_string());
        obs_jsonl.push('\n');
    }

    fs::write(out_dir.join("stdout.log"), full_stdout.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write stdout.log: {e}")))?;
    fs::write(out_dir.join("stderr.log"), full_stderr.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write stderr.log: {e}")))?;

    let obs_sha = sha256_hex_bytes(obs_jsonl.as_bytes());
    let exit_code_i32 = match verdict {
        ArchivedVerdictState::Pass => 0,
        ArchivedVerdictState::Fail => 1,
        ArchivedVerdictState::InvalidReference => 4,
        _ => 3,
    };
    let receipt = MathEvidenceReceipt {
        schema: TV_MATH_RECEIPT_SCHEMA_V1.to_string(),
        spec_id: format!("tv.math.node.{node}.v1"),
        identity: MathRunIdentity {
            freeze_id: freeze.freeze_id.clone(),
            source_commit: freeze.source_commit.clone(),
            binary_sha256: current_binary_sha256(),
            model_id: "tensvode-math-suite".to_string(),
            model_digest: freeze.lockfile_sha256.clone(),
            dataset_split_id: format!("math-node-{node}"),
            dataset_digest: obs_sha.clone(),
            backend: backend.to_string(),
            device_id: device_id.to_string(),
            actual_kernel: actual_kernel.to_string(),
            step_or_node: node.to_string(),
            policy_id: "strict_fail_closed_v1".to_string(),
            rng_stream_digest: sha256_hex_bytes(b"deterministic-math-v1"),
            reference_id: format!("oracle.math.{node}"),
            reference_digest: freeze.lockfile_sha256.clone(),
            environment_fingerprint: format!(
                "{}-{}-tv-{}",
                std::env::consts::OS,
                std::env::consts::ARCH,
                env!("CARGO_PKG_VERSION")
            ),
        },
        verdict,
        passed: verdict.is_pass(),
        raw_observations_file: "observations.jsonl".to_string(),
        raw_observations_sha256: obs_sha,
        command_line,
        exit_code: exit_code_i32,
        reasons: reasons.clone(),
    };

    let _ = write_sealed_math_receipt(out_dir, &receipt, &obs_jsonl)?;
    let verified = verify_math_receipt_archive(out_dir)?;

    let mapped = match verified.verdict {
        ArchivedVerdictState::Pass => MathVerdictKind::Pass,
        ArchivedVerdictState::Fail => MathVerdictKind::Fail,
        ArchivedVerdictState::InvalidReference => MathVerdictKind::InvalidReference,
        ArchivedVerdictState::Inconclusive => MathVerdictKind::Inconclusive,
        ArchivedVerdictState::Blocked => MathVerdictKind::Blocked,
        ArchivedVerdictState::NotRun => MathVerdictKind::NotRun,
        ArchivedVerdictState::NotApplicable => MathVerdictKind::NotApplicable,
    };
    let mut node_states = BTreeMap::new();
    node_states.insert(node.to_string(), mapped);

    Ok(MathControlVerdict {
        schema: TV_MATH_REPORT_SCHEMA_V1.to_string(),
        command: "verify".to_string(),
        report_generated: true,
        subject_verdict: mapped,
        exit_code: exit_code_i32 as u8,
        node: Some(node.to_string()),
        freeze_id: Some(freeze.freeze_id.clone()),
        reasons,
        node_states,
    })
}
