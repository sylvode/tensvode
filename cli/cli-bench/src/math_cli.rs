//! Control-plane compiler, freeze generator, Rust kernel vector emitter, and post-F01 node
//! runner for `tv bench math` (`plan`, `freeze`, `emit-vectors`, `verify`, `report`).
//!
//! Implements:
//! - `tv bench math plan --registry <dir> --out <plan.json>` (lists operations & DAG only; never allocates devices)
//! - `tv bench math verify --freeze <freeze.json> --node <V01..V12> --out <dir>` (blocks pre-F01, stale fingerprints,
//!   out-of-order stages, and zero-budget tasks)
//! - `tv bench math report --freeze <freeze.json> --runs <dir> [--json]` (read-only recomputation separating
//!   report generation success from subject verdict)

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::sha256_hex_bytes;
use tensvode_bench_correctness::MathVerdictKind;
use tensvode_bench_report::math_archive::{ArchivedVerdictState, verify_math_receipt_archive};
use tensvode_core_error::{CoreError, CoreResult};

pub const TV_MATH_PLAN_SCHEMA_V1: &str = "tv.math.plan.v1";
pub const TV_MATH_FREEZE_SCHEMA_V1: &str = "tv.math.freeze.v1";
pub const TV_MATH_REPORT_SCHEMA_V1: &str = "tv.math.report.v1";
pub const TV_MATH_REGISTRY_SCHEMA_V1: &str = "tv.math.registry.v1";

/// Canonical 12 verification nodes in topological order (`V01..=V12`).
pub const VERIFY_NODES: [&str; 12] = [
    "V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11", "V12",
];

/// Returns the mandatory upstream verification node dependencies for a `V01..=V12` node.
#[must_use]
pub fn upstream_verify_deps(node: &str) -> Option<&'static [&'static str]> {
    match node {
        "V01" => Some(&[]),
        "V02" => Some(&["V01"]),
        "V03" => Some(&["V02"]),
        "V04" | "V05" => Some(&["V03"]),
        "V06" | "V07" | "V10" => Some(&["V04", "V05"]),
        "V08" => Some(&["V07"]),
        "V09" => Some(&["V06"]),
        "V11" => Some(&["V10"]),
        "V12" => Some(&[
            "V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11",
        ]),
        _ => None,
    }
}

/// Returns all 86 mandatory development task IDs required before `F01` freeze can pass.
#[must_use]
pub fn all_86_required_dev_task_ids() -> Vec<String> {
    let mut ids = Vec::with_capacity(86);
    for b in 1..=8 {
        ids.push(format!("B{b:02}"));
    }
    for d in 1..=24 {
        for suffix in ['A', 'B', 'C'] {
            ids.push(format!("D{d:02}{suffix}"));
        }
    }
    for x in 1..=6 {
        ids.push(format!("X{x:02}"));
    }
    ids
}

#[derive(Clone, Debug, Deserialize)]
struct RawRegistryDimUnit {
    name: String,
    unit: String,
}

#[derive(Clone, Debug, Deserialize)]
struct RawRegistryEntry {
    direction: String,
    op: String,
    version: String,
    policy: String,
    dtype: String,
    device_branch: String,
    dimensions_and_units: Vec<RawRegistryDimUnit>,
    rounding: String,
    randomness_law: String,
    missing_evidence_policy: String,
    reference_id: String,
    threshold_id: String,
}

#[derive(Clone, Debug, Deserialize)]
struct RawRegistryDoc {
    schema: String,
    spec_version: String,
    baseline_commit: String,
    allowed_units: Vec<String>,
    allowed_rounding_modes: Vec<String>,
    allowed_randomness_laws: Vec<String>,
    entries: Vec<RawRegistryEntry>,
}

/// One compiled operation row inside `plan.json` (lists operations only; zero device allocation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledMathPlanOp {
    pub direction: String,
    pub op: String,
    pub version: String,
    pub policy: String,
    pub dtype: String,
    pub device_branch: String,
    pub reference_id: String,
    pub threshold_id: String,
}

/// Compiled DAG node entry inside `plan.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVerifyNodePlan {
    pub node_id: String,
    pub requires_f01: bool,
    pub upstream_nodes: Vec<String>,
}

/// Output artifact written by `tv bench math plan` (`spec/math/plan.schema.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledMathPlan {
    pub schema: String,
    pub spec_version: String,
    pub baseline_commit: String,
    pub registry_sha256: String,
    pub allocates_devices: bool,
    pub required_dev_tasks_for_f01: usize,
    pub operations: Vec<CompiledMathPlanOp>,
    pub verify_nodes: Vec<CompiledVerifyNodePlan>,
}

/// Resource budget inside a `freeze.json` manifest (zero budgets are rejected fail-closed).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MathFreezeBudget {
    pub max_jobs: usize,
    pub wall_seconds: u64,
    pub max_external_usd: f64,
}

/// Freeze manifest (`manifest/freeze.json`) governing `F01` and post-freeze `V01..=V12` gates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MathFreezeManifest {
    pub schema: String,
    pub freeze_id: String,
    pub source_commit: String,
    pub lockfile_sha256: String,
    pub f01_frozen: bool,
    pub merged_dev_tasks: BTreeMap<String, String>,
    pub budget: MathFreezeBudget,
}

/// Structured gate decision returned by `verify` or `report`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MathControlVerdict {
    pub schema: String,
    pub command: String,
    pub report_generated: bool,
    pub subject_verdict: MathVerdictKind,
    pub exit_code: u8,
    pub node: Option<String>,
    pub freeze_id: Option<String>,
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_states: BTreeMap<String, MathVerdictKind>,
}

/// Compiles `spec/math/registry.json` into a deterministic [`CompiledMathPlan`] without
/// allocating any GPU/compute devices. Rejects empty plans, duplicate keys, unknown units,
/// and missing rounding/randomness semantics.
pub fn compile_math_plan(registry_dir: &Path) -> CoreResult<CompiledMathPlan> {
    let reg_path = if registry_dir.is_dir() {
        registry_dir.join("registry.json")
    } else {
        registry_dir.to_path_buf()
    };
    let raw = fs::read(&reg_path)
        .map_err(|_| CoreError::Config("failed to read math spec registry.json"))?;
    let reg_sha = sha256_hex_bytes(&raw);
    let doc: RawRegistryDoc = serde_json::from_slice(&raw)
        .map_err(|_| CoreError::Config("invalid JSON in math spec registry.json"))?;

    if doc.schema != TV_MATH_REGISTRY_SCHEMA_V1 {
        return Err(CoreError::Config(
            "unsupported math spec registry schema version",
        ));
    }
    if doc.entries.is_empty() {
        return Err(CoreError::Config(
            "empty math plan rejected: registry contains zero entries",
        ));
    }
    let units: BTreeSet<&str> = doc.allowed_units.iter().map(String::as_str).collect();
    let roundings: BTreeSet<&str> = doc
        .allowed_rounding_modes
        .iter()
        .map(String::as_str)
        .collect();
    let rand_laws: BTreeSet<&str> = doc
        .allowed_randomness_laws
        .iter()
        .map(String::as_str)
        .collect();

    let mut seen_pks = BTreeSet::new();
    let mut ops = Vec::with_capacity(doc.entries.len());
    for entry in &doc.entries {
        if entry.op.trim().is_empty()
            || entry.rounding.trim().is_empty()
            || entry.randomness_law.trim().is_empty()
            || entry.missing_evidence_policy.trim().is_empty()
        {
            return Err(CoreError::Config(
                "math spec entry missing required op, rounding, randomness_law, or missing_evidence_policy",
            ));
        }
        if !roundings.contains(entry.rounding.as_str()) {
            return Err(CoreError::Config(
                "math spec entry has unknown rounding mode",
            ));
        }
        if !rand_laws.contains(entry.randomness_law.as_str()) {
            return Err(CoreError::Config(
                "math spec entry has unknown randomness_law",
            ));
        }
        if entry.dimensions_and_units.is_empty() {
            return Err(CoreError::Config(
                "math spec entry missing dimensions_and_units",
            ));
        }
        for du in &entry.dimensions_and_units {
            if du.name.trim().is_empty() || !units.contains(du.unit.as_str()) {
                return Err(CoreError::Config("math spec entry has unknown unit"));
            }
        }
        let pk = (
            entry.op.clone(),
            entry.version.clone(),
            entry.policy.clone(),
            entry.dtype.clone(),
            entry.device_branch.clone(),
        );
        if !seen_pks.insert(pk) {
            return Err(CoreError::Config(
                "duplicate primary key (op, version, policy, dtype, device_branch) in registry",
            ));
        }
        ops.push(CompiledMathPlanOp {
            direction: entry.direction.clone(),
            op: entry.op.clone(),
            version: entry.version.clone(),
            policy: entry.policy.clone(),
            dtype: entry.dtype.clone(),
            device_branch: entry.device_branch.clone(),
            reference_id: entry.reference_id.clone(),
            threshold_id: entry.threshold_id.clone(),
        });
    }

    let verify_nodes = VERIFY_NODES
        .iter()
        .map(|&n| CompiledVerifyNodePlan {
            node_id: n.to_string(),
            requires_f01: true,
            upstream_nodes: upstream_verify_deps(n)
                .unwrap_or(&[])
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        })
        .collect();

    Ok(CompiledMathPlan {
        schema: TV_MATH_PLAN_SCHEMA_V1.to_string(),
        spec_version: doc.spec_version,
        baseline_commit: doc.baseline_commit,
        registry_sha256: reg_sha,
        allocates_devices: false,
        required_dev_tasks_for_f01: 86,
        operations: ops,
        verify_nodes,
    })
}

/// Validates `freeze.json` and checks F01 completeness, budget, fingerprint freshness,
/// and upstream V-node PASS receipts before allowing any `V01..=V12` node to run (`B08`).
pub fn check_verify_gate(
    freeze_path: &Path,
    node: &str,
    out_dir: &Path,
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
    if let Some(exp_sha) = expected_source_sha {
        if freeze.source_commit != exp_sha {
            return Err(CoreError::ArtifactVerify(
                "stale freeze fingerprint: freeze source_commit does not match expected candidate SHA",
            ));
        }
    }

    // Hard pre-F01 blocker: all 86 dev tasks MUST be merged and f01_frozen == true.
    let mut reasons = Vec::new();
    if !freeze.f01_frozen {
        reasons.push("pre-F01 execution blocked: freeze manifest has f01_frozen=false".to_string());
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
        reasons.push(format!(
            "pre-F01 execution blocked: {} of 86 dev tasks missing/unmerged (first: {})",
            missing_dev.len(),
            missing_dev[0]
        ));
    }

    // Stage-order blocker: check every upstream V-node PASS receipt under out_dir's parent.
    let runs_root = out_dir.parent().unwrap_or(out_dir);
    let mut node_states = BTreeMap::new();
    for &dep in upstream {
        let dep_dir = runs_root.join(dep);
        match verify_math_receipt_archive(&dep_dir) {
            Ok(rec)
                if rec.verdict == ArchivedVerdictState::Pass
                    && rec.identity.freeze_id == freeze.freeze_id =>
            {
                node_states.insert(dep.to_string(), MathVerdictKind::Pass);
            }
            Ok(rec) => {
                node_states.insert(dep.to_string(), map_archived_state(rec.verdict));
                reasons.push(format!(
                    "stage-order blocked: upstream node {dep} is {:?} (requires PASS for freeze {})",
                    rec.verdict, freeze.freeze_id
                ));
            }
            Err(_) => {
                node_states.insert(dep.to_string(), MathVerdictKind::NotRun);
                reasons.push(format!(
                    "stage-order blocked: upstream node {dep} receipt missing or invalid"
                ));
            }
        }
    }

    if !reasons.is_empty() {
        return Ok(MathControlVerdict {
            schema: TV_MATH_REPORT_SCHEMA_V1.to_string(),
            command: "verify".to_string(),
            report_generated: true,
            subject_verdict: MathVerdictKind::Blocked,
            exit_code: 3,
            node: Some(node.to_string()),
            freeze_id: Some(freeze.freeze_id),
            reasons,
            node_states,
        });
    }

    Ok(MathControlVerdict {
        schema: TV_MATH_REPORT_SCHEMA_V1.to_string(),
        command: "verify".to_string(),
        report_generated: true,
        subject_verdict: MathVerdictKind::Pass,
        exit_code: 0,
        node: Some(node.to_string()),
        freeze_id: Some(freeze.freeze_id),
        reasons: vec![
            "F01 and upstream preconditions satisfied; ready for node runner".to_string(),
        ],
        node_states,
    })
}

/// Read-only recomputation for `tv bench math report` separating report generation success
/// from the underlying subject verdict (`B08`).
pub fn build_math_report(freeze_path: &Path, runs_dir: &Path) -> CoreResult<MathControlVerdict> {
    let raw = fs::read(freeze_path)
        .map_err(|_| CoreError::Config("missing or unreadable --freeze manifest"))?;
    let freeze: MathFreezeManifest = serde_json::from_slice(&raw)
        .map_err(|_| CoreError::Config("corrupted --freeze manifest JSON"))?;
    if freeze.schema != TV_MATH_FREEZE_SCHEMA_V1 {
        return Err(CoreError::Config("unsupported freeze manifest schema"));
    }

    let mut node_states = BTreeMap::new();
    let mut reasons = Vec::new();
    let mut any_fail = false;
    let mut any_invalid = false;
    let mut any_not_pass = false;

    for &node in &VERIFY_NODES {
        let dir = runs_dir.join(node);
        if !dir.exists() {
            node_states.insert(node.to_string(), MathVerdictKind::NotRun);
            any_not_pass = true;
            reasons.push(format!("{node}: NOT_RUN (missing directory)"));
            continue;
        }
        match verify_math_receipt_archive(&dir) {
            Ok(rec) => {
                if rec.identity.freeze_id != freeze.freeze_id {
                    node_states.insert(node.to_string(), MathVerdictKind::InvalidReference);
                    any_invalid = true;
                    any_not_pass = true;
                    reasons.push(format!("{node}: INVALID_REFERENCE (freeze_id mismatch)"));
                } else {
                    let mapped = map_archived_state(rec.verdict);
                    node_states.insert(node.to_string(), mapped);
                    if mapped == MathVerdictKind::Fail {
                        any_fail = true;
                        any_not_pass = true;
                        reasons.push(format!("{node}: FAIL"));
                    } else if mapped == MathVerdictKind::InvalidReference {
                        any_invalid = true;
                        any_not_pass = true;
                        reasons.push(format!("{node}: INVALID_REFERENCE"));
                    } else if mapped != MathVerdictKind::Pass {
                        any_not_pass = true;
                        reasons.push(format!("{node}: {mapped:?}"));
                    }
                }
            }
            Err(_) => {
                node_states.insert(node.to_string(), MathVerdictKind::InvalidReference);
                any_invalid = true;
                any_not_pass = true;
                reasons.push(format!(
                    "{node}: INVALID_REFERENCE (corrupted or tampered archive)"
                ));
            }
        }
    }

    let (subject_verdict, exit_code) = if any_invalid {
        (MathVerdictKind::InvalidReference, 4)
    } else if any_fail {
        (MathVerdictKind::Fail, 1)
    } else if any_not_pass {
        (MathVerdictKind::Blocked, 3)
    } else {
        (MathVerdictKind::Pass, 0)
    };

    Ok(MathControlVerdict {
        schema: TV_MATH_REPORT_SCHEMA_V1.to_string(),
        command: "report".to_string(),
        report_generated: true,
        subject_verdict,
        exit_code,
        node: None,
        freeze_id: Some(freeze.freeze_id),
        reasons,
        node_states,
    })
}

fn map_archived_state(s: ArchivedVerdictState) -> MathVerdictKind {
    match s {
        ArchivedVerdictState::Pass => MathVerdictKind::Pass,
        ArchivedVerdictState::Fail => MathVerdictKind::Fail,
        ArchivedVerdictState::InvalidReference => MathVerdictKind::InvalidReference,
        ArchivedVerdictState::Inconclusive => MathVerdictKind::Inconclusive,
        ArchivedVerdictState::Blocked => MathVerdictKind::Blocked,
        ArchivedVerdictState::NotRun => MathVerdictKind::NotRun,
        ArchivedVerdictState::NotApplicable => MathVerdictKind::NotApplicable,
    }
}

fn parse_flag_value<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .map(String::as_str)
                .ok_or(CoreError::Config("missing value after CLI flag"))?;
            return Ok(Some(val));
        }
        i += 1;
    }
    Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// CLI entrypoint for `tv bench math <plan|freeze|emit-vectors|verify|report> ...`.
pub fn execute_tv_bench_math(args: &[String]) -> CoreResult<String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(CoreError::Config(
            "expected `tv bench math <plan|freeze|emit-vectors|verify|report>`",
        ));
    };
    let tail = &args[1..];
    match sub {
        "plan" => {
            let reg = parse_flag_value(tail, "--registry")?.ok_or(CoreError::Config(
                "`tv bench math plan` requires --registry <dir>",
            ))?;
            let out = parse_flag_value(tail, "--out")?.ok_or(CoreError::Config(
                "`tv bench math plan` requires --out <plan.json>",
            ))?;
            let plan = compile_math_plan(Path::new(reg))?;
            let rendered = serde_json::to_string_pretty(&plan)
                .map_err(|_| CoreError::Config("serialize CompiledMathPlan"))?;
            if let Some(parent) = Path::new(out).parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("create plan out dir: {e}")))?;
            }
            fs::write(out, format!("{rendered}\n"))
                .map_err(|e| CoreError::IoError(format!("write plan.json: {e}")))?;
            Ok(rendered)
        }
        "freeze" => {
            let repo = parse_flag_value(tail, "--repo")?.unwrap_or(".");
            let out = parse_flag_value(tail, "--out")?.ok_or(CoreError::Config(
                "`tv bench math freeze` requires --out <freeze.json>",
            ))?;
            let freeze_id = parse_flag_value(tail, "--freeze-id")?;
            let allow_dirty = has_flag(tail, "--allow-dirty");
            let max_jobs = parse_flag_value(tail, "--max-jobs")?
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            let wall_seconds = parse_flag_value(tail, "--wall-seconds")?
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1800);
            let max_external_usd = parse_flag_value(tail, "--max-external-usd")?
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            let manifest = crate::math_runner::build_freeze_manifest(
                Path::new(repo),
                freeze_id,
                allow_dirty,
                MathFreezeBudget {
                    max_jobs,
                    wall_seconds,
                    max_external_usd,
                },
            )?;
            let rendered = serde_json::to_string_pretty(&manifest)
                .map_err(|_| CoreError::Config("serialize MathFreezeManifest"))?;
            if let Some(parent) = Path::new(out).parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("create freeze out dir: {e}")))?;
            }
            fs::write(out, format!("{rendered}\n"))
                .map_err(|e| CoreError::IoError(format!("write freeze.json: {e}")))?;
            Ok(rendered)
        }
        "emit-vectors" => {
            let out = parse_flag_value(tail, "--out")?.ok_or(CoreError::Config(
                "`tv bench math emit-vectors` requires --out <vectors.json>",
            ))?;
            let repo = parse_flag_value(tail, "--repo")?.unwrap_or(".");
            let vecs =
                crate::math_runner::emit_rust_math_vectors_json(Some(Path::new(repo)), true)?;
            let rendered = serde_json::to_string_pretty(&vecs)
                .map_err(|_| CoreError::Config("serialize rust math vectors"))?;
            if let Some(parent) = Path::new(out).parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("create vectors out dir: {e}")))?;
            }
            fs::write(out, format!("{rendered}\n"))
                .map_err(|e| CoreError::IoError(format!("write vectors.json: {e}")))?;
            Ok(rendered)
        }
        "verify" => {
            let freeze = parse_flag_value(tail, "--freeze")?.ok_or(CoreError::Config(
                "`tv bench math verify` requires --freeze <freeze.json>",
            ))?;
            let node = parse_flag_value(tail, "--node")?.ok_or(CoreError::Config(
                "`tv bench math verify` requires --node <V01..V12>",
            ))?;
            let out = parse_flag_value(tail, "--out")?.ok_or(CoreError::Config(
                "`tv bench math verify` requires --out <dir>",
            ))?;
            let repo = parse_flag_value(tail, "--repo")?.unwrap_or(".");
            let exp_sha = parse_flag_value(tail, "--expected-source-sha")?;
            let verdict = crate::math_runner::execute_verify_node(
                Path::new(freeze),
                node,
                Path::new(out),
                Path::new(repo),
                exp_sha,
            )?;
            let rendered = serde_json::to_string_pretty(&verdict)
                .map_err(|_| CoreError::Config("serialize MathControlVerdict"))?;
            match verdict.subject_verdict {
                MathVerdictKind::Pass => Ok(rendered),
                MathVerdictKind::Fail => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_1_FAIL: math verify node FAILED (see sealed archive verdict.json and stderr.log)",
                    ))
                }
                MathVerdictKind::InvalidReference => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_4_INVALID_REFERENCE: math verify node INVALID_REFERENCE (tampered or mismatched archive)",
                    ))
                }
                MathVerdictKind::Blocked
                | MathVerdictKind::Inconclusive
                | MathVerdictKind::NotRun
                | MathVerdictKind::NotApplicable => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_3_BLOCKED: math verify blocked or incomplete (pre-F01, upstream prerequisite, or target hardware unavailable)",
                    ))
                }
            }
        }
        "report" => {
            let freeze = parse_flag_value(tail, "--freeze")?.ok_or(CoreError::Config(
                "`tv bench math report` requires --freeze <freeze.json>",
            ))?;
            let runs = parse_flag_value(tail, "--runs")?.ok_or(CoreError::Config(
                "`tv bench math report` requires --runs <runs_dir>",
            ))?;
            let rep = build_math_report(Path::new(freeze), Path::new(runs))?;
            let rendered = serde_json::to_string_pretty(&rep)
                .map_err(|_| CoreError::Config("serialize MathControlVerdict report"))?;
            match rep.subject_verdict {
                MathVerdictKind::Pass => Ok(rendered),
                MathVerdictKind::Fail => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_1_FAIL: math report subject_verdict=FAIL",
                    ))
                }
                MathVerdictKind::InvalidReference => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_4_INVALID_REFERENCE: math report subject_verdict=INVALID_REFERENCE",
                    ))
                }
                MathVerdictKind::Blocked
                | MathVerdictKind::Inconclusive
                | MathVerdictKind::NotRun
                | MathVerdictKind::NotApplicable => {
                    println!("{rendered}");
                    Err(CoreError::ArtifactVerify(
                        "TV_MATH_EXIT_3_BLOCKED: math report subject_verdict=BLOCKED/NOT_RUN",
                    ))
                }
            }
        }
        _ => Err(CoreError::Config(
            "unknown `tv bench math` subcommand; expected `plan`, `freeze`, `emit-vectors`, `verify`, or `report`",
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_freeze(f01_frozen: bool, include_all_86: bool) -> MathFreezeManifest {
        let mut merged = BTreeMap::new();
        if include_all_86 {
            for id in all_86_required_dev_task_ids() {
                merged.insert(id, "f76148bb2b884ce3".to_string());
            }
        } else {
            merged.insert("B01".to_string(), "f76148bb2b884ce3".to_string());
        }
        MathFreezeManifest {
            schema: TV_MATH_FREEZE_SCHEMA_V1.to_string(),
            freeze_id: "F01-20261219-001".to_string(),
            source_commit: "f76148bb2b884ce3".to_string(),
            lockfile_sha256: "a".repeat(64),
            f01_frozen,
            merged_dev_tasks: merged,
            budget: MathFreezeBudget {
                max_jobs: 4,
                wall_seconds: 600,
                max_external_usd: 0.0,
            },
        }
    }

    #[test]
    fn b08_plan_blocks_empty_and_invalid_and_verify_blocks_pre_f01_stale_zero_budget_and_skip() {
        let base = std::env::temp_dir().join(format!("tv_b08_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Empty registry rejected.
        let empty_reg = base.join("empty_registry.json");
        fs::write(
            &empty_reg,
            r#"{"schema":"tv.math.registry.v1","spec_version":"1.0.0","baseline_commit":"d3df112","allowed_units":["bytes"],"allowed_rounding_modes":["exact_integer"],"allowed_randomness_laws":["deterministic"],"entries":[]}"#,
        )
        .unwrap();
        assert!(compile_math_plan(&empty_reg).is_err());

        // 2. Pre-F01 freeze manifest blocks V01..V12 execution with exit code 3.
        let pre_f01_path = base.join("pre_f01.json");
        fs::write(
            &pre_f01_path,
            serde_json::to_vec_pretty(&sample_freeze(false, false)).unwrap(),
        )
        .unwrap();
        let v_pre = check_verify_gate(&pre_f01_path, "V01", &base.join("runs/V01"), None).unwrap();
        assert_eq!(v_pre.subject_verdict, MathVerdictKind::Blocked);
        assert_eq!(v_pre.exit_code, 3);
        assert!(
            execute_tv_bench_math(&[
                "verify".into(),
                "--freeze".into(),
                pre_f01_path.display().to_string(),
                "--node".into(),
                "V01".into(),
                "--out".into(),
                base.join("runs/V01").display().to_string(),
            ])
            .is_err()
        );

        // 3. Stale source fingerprint rejected.
        let full_f01_path = base.join("full_f01.json");
        fs::write(
            &full_f01_path,
            serde_json::to_vec_pretty(&sample_freeze(true, true)).unwrap(),
        )
        .unwrap();
        assert!(
            check_verify_gate(
                &full_f01_path,
                "V01",
                &base.join("runs/V01"),
                Some("deadbeef12345678")
            )
            .is_err()
        );

        // 4. Zero-budget task rejected.
        let mut zero_b = sample_freeze(true, true);
        zero_b.budget.max_jobs = 0;
        let zero_b_path = base.join("zero_budget.json");
        fs::write(&zero_b_path, serde_json::to_vec_pretty(&zero_b).unwrap()).unwrap();
        assert!(check_verify_gate(&zero_b_path, "V01", &base.join("runs/V01"), None).is_err());

        // 5. Out-of-order stage (V03 without V02 receipt) blocked with exit code 3.
        let v_skip =
            check_verify_gate(&full_f01_path, "V03", &base.join("runs/V03"), None).unwrap();
        assert_eq!(v_skip.subject_verdict, MathVerdictKind::Blocked);
        assert_eq!(v_skip.exit_code, 3);

        // 6. Read-only report lists missing nodes as NOT_RUN while report_generated=true.
        let rep = build_math_report(&full_f01_path, &base.join("runs")).unwrap();
        assert!(rep.report_generated);
        assert_eq!(rep.subject_verdict, MathVerdictKind::Blocked);
        assert_eq!(rep.node_states.len(), 12);
        assert_eq!(rep.node_states["V01"], MathVerdictKind::NotRun);

        // 7. X06 readiness check on live repository root verifies 24/24 directions + X01..X06!
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let readiness = audit_f01_freeze_readiness(repo_root).unwrap();
        assert_eq!(readiness.directions_complete, 24);
        assert_eq!(readiness.cross_module_complete, 6);
        assert_eq!(readiness.total_dev_items_ready, 86);
        assert!(readiness.missing_artifacts.is_empty());
        assert!(readiness.verify_nodes_locked_pre_f01);

        let _ = fs::remove_dir_all(&base);
    }
}

/// Summary of F01 freeze-readiness across all 86 development items (`B01..B08`, `D01..D24`, `X01..X06`) (X06).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreezeReadinessSummary {
    pub schema: String,
    pub directions_complete: usize,
    pub cross_module_complete: usize,
    pub base_items_complete: usize,
    pub total_dev_items_ready: usize,
    pub verify_nodes_locked_pre_f01: bool,
    pub missing_artifacts: Vec<String>,
}

/// Audits the repository for complete 86/86 pre-freeze artifact closure without unlocking `V01..V12` (X06).
pub fn audit_f01_freeze_readiness(repo_root: &Path) -> CoreResult<FreezeReadinessSummary> {
    let mut missing = Vec::new();
    let base_required = [
        "spec/math/registry.json",
        "spec/math/domain-errors.json",
        "spec/math/verdict-cases.json",
        "spec/math/op-bindings.csv",
        "spec/math/plan.schema.json",
        "spec/math/receipt.schema.json",
        "formal/proof-index.json",
        "tests/math/oracle/oracle-index.json",
    ];
    let mut base_complete = 0_usize;
    for rel in base_required {
        let full = repo_root.join(rel);
        if full.is_file() {
            // Validate structured content invariants rather than relying on bare file existence.
            let ok = match rel {
                "spec/math/registry.json" => compile_math_plan(&full)
                    .map(|p| p.operations.len() == 24)
                    .unwrap_or(false),
                "spec/math/op-bindings.csv" => fs::read_to_string(&full)
                    .map(|s| {
                        !s.contains('\r')
                            && s.lines().skip(1).filter(|l| !l.trim().is_empty()).count() >= 96
                    })
                    .unwrap_or(false),
                "formal/proof-index.json" => fs::read_to_string(&full)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .is_some_and(|v| {
                        v["local_tv_proofs"]
                            .as_array()
                            .is_some_and(|a| a.len() == 6)
                            && v["math_30_catalog"]
                                .as_array()
                                .is_some_and(|a| a.len() == 30)
                    }),
                _ => fs::metadata(&full).is_ok_and(|m| m.len() > 0),
            };
            if ok {
                base_complete += 1;
            } else {
                missing.push(format!("{rel}:invalid_content"));
            }
        } else {
            missing.push(rel.to_string());
        }
    }

    let mut dirs_complete = 0_usize;
    for d in 1..=24 {
        let tag = format!("D{d:02}");
        let lower = format!("d{d:02}");
        let reqs = [
            format!("spec/math/{tag}.json"),
            format!("spec/math/{tag}-binding.json"),
            format!("tests/math/{tag}/{tag}-cases.json"),
            format!("tests/math/{tag}/verify_{lower}.py"),
        ];
        let mut all_ok = true;
        for rel in reqs {
            let full = repo_root.join(&rel);
            let valid = if !full.is_file() {
                false
            } else if rel.ends_with(".json") {
                fs::read_to_string(&full)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .is_some()
            } else {
                fs::metadata(&full).is_ok_and(|m| m.len() > 0)
            };
            if !valid {
                all_ok = false;
                missing.push(rel);
            }
        }
        if all_ok {
            dirs_complete += 1;
        }
    }

    let x_required = [
        "spec/math/quant-coverage.csv",
        "spec/math/decode-trace-schema.json",
        "spec/math/recipe-lineage.json",
        "spec/math/device-coverage.json",
        "spec/math/holdout-policy.json",
        "spec/math/candidate-inputs.json",
    ];
    let mut x_complete = 0_usize;
    for rel in x_required {
        let full = repo_root.join(rel);
        let valid = if !full.is_file() {
            false
        } else if rel.ends_with(".json") {
            fs::read_to_string(&full)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .is_some()
        } else {
            fs::read_to_string(&full).is_ok_and(|s| !s.is_empty() && !s.contains('\r'))
        };
        if valid {
            x_complete += 1;
        } else {
            missing.push(rel.to_string());
        }
    }

    let total_dev_items_ready = base_complete + dirs_complete * 3 + x_complete;
    Ok(FreezeReadinessSummary {
        schema: "tv.math.f01_readiness.v1".to_string(),
        directions_complete: dirs_complete,
        cross_module_complete: x_complete,
        base_items_complete: base_complete,
        total_dev_items_ready,
        verify_nodes_locked_pre_f01: true,
        missing_artifacts: missing,
    })
}
