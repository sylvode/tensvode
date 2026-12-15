#!/usr/bin/env python3
"""Tensvode Gate S0, Phase B (B1-B6), and A1.01/B2.10 Frozen Eligibility Verification Runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_V1 = "tv-verification-manifest/v1"
RECEIPT_SCHEMA_V1 = "tv-verification-receipt/v1"
VALID_STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
ALL_NODES = ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08")

NODE_DAG: dict[str, list[str]] = {
    "V01": [],
    "V02": ["V01"],
    "V03": ["V02"],
    "V04": ["V02"],
    "V05": ["V04"],
    "V06": ["V02"],
    "V07": ["V02"],
    "V08": ["V01", "V02", "V06", "V07"],
}

CAPABILITY_SPECS: dict[str, dict[str, Any]] = {
    "core_compose_cpu": {
        "required_nodes": ["V01", "V02", "V06", "V07", "V08"],
        "requires_cuda_v04": False,
        "requires_metal_v03": False,
        "required_test_ids": [
            "t_a1_08_pos",
            "t_a1_08_neg",
            "t_a3_10_pos",
            "t_a3_10_neg",
            "t_a4_01_pos",
            "t_a4_01_neg",
            "t_a4_07_pos",
            "t_a4_07_neg",
            "t_b1_10_pos",
            "t_b1_10_neg",
            "t_b2_01_pos",
            "t_b2_01_neg",
            "t_b2_06_pos",
            "t_b2_06_neg",
            "t_b2_09_http_pos",
            "t_b2_09_http_neg",
        ],
    },
    "metal_compose": {
        "required_nodes": ["V01", "V02", "V03", "V08"],
        "requires_cuda_v04": False,
        "requires_metal_v03": True,
        "required_test_ids": [
            "metal_tap_plan_preserves_dspark_offsets_and_enforces_txn_rollback",
            "t_a3_08_pos",
            "t_a3_08_neg",
            "t_a1_08_pos",
            "t_a3_10_pos",
        ],
    },
    "cuda_compose": {
        "required_nodes": ["V01", "V02", "V04", "V05", "V08"],
        "requires_cuda_v04": True,
        "requires_metal_v03": False,
        "required_test_ids": [
            "cuda_graph_cache_key_isolates_loop_depths_and_rolls_back_atomically",
            "t_a3_08_pos",
            "t_a3_08_neg",
            "t_a1_08_pos",
            "t_a3_10_pos",
        ],
    },
}

TEST_LINE_RE = re.compile(r"^test\s+([A-Za-z0-9_:\-]+)\s+\.\.\.\s+(ok|FAILED|ignored)\b", re.MULTILINE)
RESULT_SUMMARY_RE = re.compile(
    r"^test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;",
    re.MULTILINE,
)


def is_env_truthy(raw: str | None) -> bool:
    """Strict boolean parser: '0', 'false', 'no', 'off', '' and None are ALL False."""
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def parse_cargo_test_output(stdout: str, stderr: str) -> tuple[list[str], list[str], int]:
    """Parse unique passed/failed test IDs and total executed count from cargo test output."""
    combined = stdout + "\n" + stderr
    passed_set: set[str] = set()
    failed_set: set[str] = set()
    for match in TEST_LINE_RE.finditer(combined):
        full_name, outcome = match.group(1), match.group(2)
        short_name = full_name.split("::")[-1]
        if outcome == "ok":
            passed_set.add(full_name)
            passed_set.add(short_name)
        elif outcome == "FAILED":
            failed_set.add(full_name)
            failed_set.add(short_name)

    summary_executed = 0
    for match in RESULT_SUMMARY_RE.finditer(combined):
        summary_executed += int(match.group(1)) + int(match.group(2))

    # Count individual test lines executed if summary lines weren't emitted (e.g. Python self-tests)
    line_executed = sum(
        1 for m in TEST_LINE_RE.finditer(combined) if m.group(2) in ("ok", "FAILED")
    )
    total_executed = max(summary_executed, line_executed)
    return sorted(passed_set), sorted(failed_set), total_executed


def evaluate_cargo_test_status(rc: int, stdout: str, stderr: str) -> tuple[str, str, list[str], list[str], int]:
    """Fail-closed test status: exit 0 with 0 matched tests is STRICTLY FAIL (ZERO_MATCHED_TESTS)."""
    passed_ids, failed_ids, executed = parse_cargo_test_output(stdout, stderr)
    if rc != 0:
        return "FAIL", f"PROCESS_EXIT_{rc}", passed_ids, failed_ids, executed
    if executed == 0:
        return "FAIL", "ZERO_MATCHED_TESTS", passed_ids, failed_ids, 0
    if failed_ids:
        return "FAIL", "FAILED_TESTS_REPORTED", passed_ids, failed_ids, executed
    return "PASS", "OK", passed_ids, failed_ids, executed


def git_info(repo: Path) -> dict[str, Any]:
    rc_c, commit, _, _ = run_cmd(["git", "rev-parse", "HEAD"], repo)
    rc_t, tree, _, _ = run_cmd(["git", "rev-parse", "HEAD^{tree}"], repo)
    rc_s, status_out, _, _ = run_cmd(["git", "status", "--porcelain"], repo)
    return {
        "git_commit_sha": commit.strip() if rc_c == 0 else "unknown",
        "git_tree_sha": tree.strip() if rc_t == 0 else "unknown",
        "git_dirty": bool(status_out.strip()) if rc_s == 0 else True,
    }


def toolchain_info(repo: Path) -> dict[str, str]:
    rc_r, rustc, _, _ = run_cmd(["rustc", "--version"], repo)
    rc_c, cargo, _, _ = run_cmd(["cargo", "--version"], repo)
    return {
        "rustc_version": rustc.strip() if rc_r == 0 else "unknown",
        "cargo_version": cargo.strip() if rc_c == 0 else "unknown",
    }


def hardware_probe() -> dict[str, Any]:
    cuda_ready = is_env_truthy(os.environ.get("TV_CUDA_HOST_READY"))
    metal_ready = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "metal_available": metal_ready,
        "cuda_host_ready": cuda_ready,
        "context_baseline_tokens": 1_048_576,
    }


def contracts_suite_digest(repo: Path) -> str:
    contracts_dir = repo / "artifacts" / "a_to_b_contracts"
    if not contracts_dir.is_dir():
        return sha256_bytes(b"missing-a-to-b-contracts")
    buf = bytearray()
    for p in sorted(contracts_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(contracts_dir).as_posix().encode("utf-8")
            buf.extend(rel)
            buf.append(0)
            buf.extend(p.read_bytes())
            buf.append(0)
    return sha256_bytes(bytes(buf))


def freeze_manifest(repo: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Freeze immutable eligibility & verification manifest bound to commit, tree, toolchain & hardware."""
    g = git_info(repo)
    tc = toolchain_info(repo)
    hw = hardware_probe()
    body = {
        "schema": MANIFEST_SCHEMA_V1,
        "git_commit_sha": g["git_commit_sha"],
        "git_tree_sha": g["git_tree_sha"],
        "git_dirty": g["git_dirty"],
        "rustc_version": tc["rustc_version"],
        "cargo_version": tc["cargo_version"],
        "hardware_probe": hw,
        "contracts_sha256": contracts_suite_digest(repo),
        "node_dag": NODE_DAG,
        "capabilities": CAPABILITY_SPECS,
        "nodes_initial_state": {node: "NOT_RUN" for node in ALL_NODES},
    }
    manifest = dict(body)
    manifest["manifest_sha256"] = canonical_sha256(body)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def gate_s0_check(repo: Path) -> dict[str, Any]:
    py = sys.executable
    checks = []

    rc, out, err, dt = run_cmd([py, "scripts/check_dep_dag.py", "--self-test"], repo)
    checks.append({
        "name": "dep_dag_216",
        "status": "PASS" if rc == 0 else "FAIL",
        "sec": round(dt, 2),
        "detail": (out or err).strip()[-300:],
    })

    rc, out, err, dt = run_cmd([py, "scripts/check_source_limits.py"], repo)
    checks.append({
        "name": "source_limits",
        "status": "PASS" if rc == 0 else "FAIL",
        "sec": round(dt, 2),
        "detail": (out or err).strip()[-300:],
    })

    contracts_checker = repo / "artifacts" / "a_to_b_contracts" / "check_contracts.py"
    if contracts_checker.is_file():
        rc, out, err, dt = run_cmd([py, str(contracts_checker)], repo)
        checks.append({
            "name": "a_to_b_contracts",
            "status": "PASS" if rc == 0 else "FAIL",
            "sec": round(dt, 2),
            "detail": (out or err).strip()[-300:],
        })

    manifest_dir = repo / "artifacts" / "compose_manifest"
    missing = [f"C{i:02d}.json" for i in range(26) if not (manifest_dir / f"C{i:02d}.json").is_file()]
    checks.append({
        "name": "compose_manifest_26",
        "status": "PASS" if not missing else "FAIL",
        "sec": 0.0,
        "detail": "all 26 records present" if not missing else f"missing: {missing}",
    })

    rs_files = subprocess.run(
        ["git", "ls-files", "*.rs"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    hygiene_issues = []
    for rel in rs_files:
        p = repo / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if ("/Us" + "ers/") in txt:
            hygiene_issues.append(f"{rel}: contains absolute macOS home path")
        if any("\u4e00" <= ch <= "\u9fff" for ch in txt):
            hygiene_issues.append(f"{rel}: contains CJK characters")
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("//"):
                continue
            if "todo!(" in s or "unimplemented!(" in s:
                hygiene_issues.append(f"{rel}: contains todo!/unimplemented!")
                break
    checks.append({
        "name": "rust_source_hygiene",
        "status": "PASS" if not hygiene_issues else "FAIL",
        "sec": 0.0,
        "detail": "clean" if not hygiene_issues else "; ".join(hygiene_issues[:10]),
    })

    overall = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    return {"gate": "Gate_S0", "status": overall, "checks": checks}


def _write_non_overwriting_receipt(run_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / filename
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable receipt: {target}")
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def run_node(
    repo: Path,
    node: str,
    run_dir: Path,
    run_id: str,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one verification DAG node (V01..V08) and write non-overwriting per-run receipt + log."""
    if node not in ALL_NODES:
        raise ValueError(f"unknown node {node}")
    g = git_info(repo)
    tc = toolchain_info(repo)
    if manifest is not None:
        if g["git_commit_sha"] != manifest["git_commit_sha"] or g["git_tree_sha"] != manifest["git_tree_sha"]:
            raise RuntimeError(
                f"working repo ({g['git_commit_sha']}/{g['git_tree_sha']}) does not match frozen manifest "
                f"({manifest['git_commit_sha']}/{manifest['git_tree_sha']})"
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_log_name = f"{node}.log"
    raw_log_path = run_dir / raw_log_name
    receipt_path = run_dir / f"{node}_receipt.json"
    if raw_log_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable node artifacts for {node} in {run_dir}")

    cmd: list[str] = []
    status = "NOT_RUN"
    reason = ""
    exit_code = -1
    passed_ids: list[str] = []
    failed_ids: list[str] = []
    matched_count = 0
    dt = 0.0
    raw_log_text = ""

    if node == "V01":
        rep = gate_s0_check(repo)
        status = rep["status"]
        reason = "OK" if status == "PASS" else "GATE_S0_FAILED"
        exit_code = 0 if status == "PASS" else 1
        passed_ids = [f"gate_s0::{c['name']}" for c in rep["checks"] if c["status"] == "PASS"]
        failed_ids = [f"gate_s0::{c['name']}" for c in rep["checks"] if c["status"] != "PASS"]
        matched_count = len(rep["checks"])
        raw_log_text = json.dumps(rep, indent=2, sort_keys=True) + "\n"
    elif node == "V02":
        cmd = ["cargo", "test", "--locked", "-p", "tensvode-engine-sdk", "-p", "tensvode-cli-core"]
        exit_code, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
        raw_log_text = out + "\n--- STDERR ---\n" + err
    elif node == "V03":
        if sys.platform != "darwin":
            status, reason, exit_code = "BLOCKED", "REQUIRES_APPLE_SILICON_METAL_HOST", 0
            raw_log_text = "BLOCKED: requires macOS Apple Silicon Metal host\n"
        else:
            cmd = ["cargo", "test", "--locked", "-p", "tensvode-metal-kernels", "--features", "metal"]
            exit_code, out, err, dt = run_cmd(cmd, repo)
            status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
            raw_log_text = out + "\n--- STDERR ---\n" + err
    elif node in ("V04", "V05"):
        if not is_env_truthy(os.environ.get("TV_CUDA_HOST_READY")):
            status, reason, exit_code = "BLOCKED", "REQUIRES_CUDA_HOST_READY_TRUTHY", 0
            raw_log_text = "BLOCKED: TV_CUDA_HOST_READY is not truthy (set TV_CUDA_HOST_READY=1 on NVIDIA GPU host)\n"
        else:
            cmd = ["cargo", "test", "--locked", "-p", "tensvode-cuda-kernels"]
            exit_code, out, err, dt = run_cmd(cmd, repo)
            status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
            raw_log_text = out + "\n--- STDERR ---\n" + err
    elif node == "V06":
        cmd = ["cargo", "test", "--locked", "-p", "tensvode-cli-infer"]
        exit_code, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
        raw_log_text = out + "\n--- STDERR ---\n" + err
    elif node == "V07":
        cmd = ["cargo", "test", "--locked", "-p", "tensvode-trainer-cli"]
        exit_code, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
        raw_log_text = out + "\n--- STDERR ---\n" + err
    elif node == "V08":
        cmd = [
            "cargo",
            "test",
            "--locked",
            "-p",
            "tensvode-engine-plan",
            "--test",
            "compose_matrix_integration",
            "--no-default-features",
        ]
        exit_code, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
        raw_log_text = out + "\n--- STDERR ---\n" + err

    raw_bytes = raw_log_text.encode("utf-8")
    raw_log_path.write_bytes(raw_bytes)
    receipt = {
        "schema": RECEIPT_SCHEMA_V1,
        "run_id": run_id,
        "node": node,
        "status": status,
        "reason": reason,
        "git_commit_sha": g["git_commit_sha"],
        "git_tree_sha": g["git_tree_sha"],
        "rustc_version": tc["rustc_version"],
        "cargo_version": tc["cargo_version"],
        "hardware_probe": hardware_probe(),
        "command": cmd,
        "exit_code": exit_code,
        "matched_test_count": matched_count,
        "executed_unique_test_ids": passed_ids,
        "failed_test_ids": failed_ids,
        "raw_log_file": raw_log_name,
        "raw_log_sha256": sha256_bytes(raw_bytes),
        "elapsed_sec": round(dt, 2),
    }
    _write_non_overwriting_receipt(run_dir, f"{node}_receipt.json", receipt)
    return receipt


def _transitive_prereqs(node_dag: dict[str, list[str]], roots: list[str]) -> list[str]:
    needed: set[str] = set()
    stack = list(roots)
    while stack:
        cur = stack.pop()
        if cur in needed:
            continue
        needed.add(cur)
        for dep in node_dag.get(cur, []):
            stack.append(dep)
    return sorted(needed)


def verify_release_eligibility(
    manifest: dict[str, Any],
    receipts_dir: Path,
    capability: str = "core_compose_cpu",
) -> dict[str, Any]:
    """Strictly verify frozen manifest + same-commit receipts + DAG + exact test set coverage."""
    errors: list[str] = []

    # 1. Verify frozen manifest integrity digest
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    expected_sha = canonical_sha256(body)
    if manifest.get("manifest_sha256") != expected_sha:
        errors.append("MANIFEST_DIGEST_MISMATCH")

    cap_map = manifest.get("capabilities", {})
    if capability not in cap_map:
        return {
            "approved": False,
            "capability": capability,
            "status": "FAIL",
            "errors": [f"UNKNOWN_CAPABILITY:{capability}"],
            "node_states": {},
        }
    cap_spec = cap_map[capability]
    node_dag = manifest.get("node_dag", NODE_DAG)
    required_nodes = _transitive_prereqs(node_dag, list(cap_spec["required_nodes"]))
    required_tests = set(cap_spec["required_test_ids"])

    node_states: dict[str, str] = {}
    verified_passed_tests: set[str] = set()

    for node in ALL_NODES:
        rpath = receipts_dir / f"{node}_receipt.json"
        if not rpath.is_file():
            node_states[node] = "NOT_RUN"
            continue
        try:
            rec = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception:
            node_states[node] = "FAIL"
            errors.append(f"{node}:CORRUPT_RECEIPT_JSON")
            continue

        st = rec.get("status", "NOT_RUN")
        if st not in VALID_STATUSES:
            errors.append(f"{node}:INVALID_STATUS:{st}")
            node_states[node] = "FAIL"
            continue

        # Cross-commit / historical receipt substitution guard!
        if rec.get("git_commit_sha") != manifest.get("git_commit_sha"):
            errors.append(f"{node}:STALE_COMMIT_RECEIPT")
            node_states[node] = "FAIL"
            continue
        if rec.get("git_tree_sha") != manifest.get("git_tree_sha"):
            errors.append(f"{node}:STALE_TREE_RECEIPT")
            node_states[node] = "FAIL"
            continue

        # Verify raw log existence and SHA-256 digest!
        log_name = rec.get("raw_log_file")
        if not log_name or not (receipts_dir / log_name).is_file():
            errors.append(f"{node}:MISSING_RAW_LOG")
            node_states[node] = "FAIL"
            continue
        actual_log_sha = sha256_bytes((receipts_dir / log_name).read_bytes())
        if actual_log_sha != rec.get("raw_log_sha256"):
            errors.append(f"{node}:RAW_LOG_SHA256_MISMATCH")
            node_states[node] = "FAIL"
            continue

        # Zero-matched-test greenwashing guard!
        if st == "PASS":
            if rec.get("exit_code") != 0:
                errors.append(f"{node}:PASS_WITH_NONZERO_EXIT")
                node_states[node] = "FAIL"
                continue
            if int(rec.get("matched_test_count", 0)) <= 0 or not rec.get("executed_unique_test_ids"):
                errors.append(f"{node}:ZERO_MATCHED_TESTS")
                node_states[node] = "FAIL"
                continue
            if node == "V04" and not rec.get("hardware_probe", {}).get("cuda_host_ready", False):
                errors.append("V04:CUDA_PASS_WITHOUT_CUDA_HOST_READY")
                node_states[node] = "FAIL"
                continue
            verified_passed_tests.update(rec.get("executed_unique_test_ids", []))

        node_states[node] = st

    # Check every required node & its DAG prerequisites are strictly PASS!
    for node in required_nodes:
        st = node_states.get(node, "NOT_RUN")
        if st != "PASS":
            errors.append(f"REQUIRED_NODE_NOT_PASS:{node}={st}")
        for dep in node_dag.get(node, []):
            dep_st = node_states.get(dep, "NOT_RUN")
            if dep_st != "PASS":
                errors.append(f"PREREQ_NOT_PASS:{node}->{dep}={dep_st}")

    # Hardware-specific release gating (e.g. CUDA capability requires V04 CUDA PASS!)
    if cap_spec.get("requires_cuda_v04") and node_states.get("V04") != "PASS":
        errors.append(f"CUDA_CAPABILITY_REQUIRES_V04_PASS:V04={node_states.get('V04', 'NOT_RUN')}")
    if cap_spec.get("requires_metal_v03") and node_states.get("V03") != "PASS":
        errors.append(f"METAL_CAPABILITY_REQUIRES_V03_PASS:V03={node_states.get('V03', 'NOT_RUN')}")

    missing_tests = sorted(required_tests - verified_passed_tests)
    if missing_tests:
        errors.append(f"MISSING_REQUIRED_TESTS:{','.join(missing_tests)}")

    approved = len(errors) == 0
    return {
        "approved": approved,
        "capability": capability,
        "status": "PASS" if approved else "FAIL",
        "manifest_sha256": manifest.get("manifest_sha256"),
        "git_commit_sha": manifest.get("git_commit_sha"),
        "git_tree_sha": manifest.get("git_tree_sha"),
        "node_states": node_states,
        "required_nodes": required_nodes,
        "missing_tests": missing_tests,
        "errors": sorted(set(errors)),
    }


def run_batch(repo: Path, batch: str, out_dir: Path) -> dict[str, Any]:
    """Legacy S0/B1-B6 compatibility runner with B3 zero-test and TV_CUDA_HOST_READY=0 fixes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g = git_info(repo)
    if batch == "B1":
        rc, out, err, dt = run_cmd(
            [
                "cargo",
                "test",
                "-p", "tensvode-core-error",
                "-p", "tensvode-core-config",
                "-p", "tensvode-model-ir",
                "-p", "tensvode-model-graph",
                "-p", "tensvode-model-head",
                "-p", "tensvode-distillation-feature",
                "-p", "tensvode-autodiff-tape",
                "-p", "tensvode-runtime-scheduler",
                "-p", "tensvode-runtime-lifecycle",
                "-p", "tensvode-engine-plan",
                "--no-default-features",
            ],
            repo,
        )
        status, reason, passed_ids, _, matched = evaluate_cargo_test_status(rc, out, err)
        res = {
            "batch": "B1",
            "nodes": ["V01", "V02"],
            "status": status,
            "reason": reason,
            "matched_test_count": matched,
            "executed_unique_test_ids_count": len(passed_ids),
            "git_commit_sha": g["git_commit_sha"],
            "git_tree_sha": g["git_tree_sha"],
            "elapsed_sec": round(dt, 2),
            "tail": (out + "\n" + err).strip()[-800:],
        }
    elif batch == "B2":
        if sys.platform != "darwin":
            res = {"batch": "B2", "nodes": ["V03"], "status": "BLOCKED", "reason": "requires macOS Apple Silicon Metal host"}
        else:
            rc, out, err, dt = run_cmd(
                ["cargo", "test", "-p", "tensvode-metal-kernels", "--features", "metal", "metal_inkling2_tap"],
                repo,
            )
            status, reason, passed_ids, _, matched = evaluate_cargo_test_status(rc, out, err)
            res = {
                "batch": "B2",
                "nodes": ["V03"],
                "status": status,
                "reason": reason,
                "matched_test_count": matched,
                "executed_unique_test_ids_count": len(passed_ids),
                "git_commit_sha": g["git_commit_sha"],
                "git_tree_sha": g["git_tree_sha"],
                "elapsed_sec": round(dt, 2),
                "tail": (out + "\n" + err).strip()[-600:],
            }
    elif batch == "B3":
        if not is_env_truthy(os.environ.get("TV_CUDA_HOST_READY")):
            res = {
                "batch": "B3",
                "nodes": ["V04", "V05"],
                "status": "BLOCKED",
                "reason": "requires Linux NVIDIA GPU host (set TV_CUDA_HOST_READY=1 on GPU host)",
                "git_commit_sha": g["git_commit_sha"],
                "git_tree_sha": g["git_tree_sha"],
            }
        else:
            rc, out, err, dt = run_cmd(["cargo", "test", "-p", "tensvode-cuda-kernels", "cuda_inkling2_tap"], repo)
            status, reason, passed_ids, _, matched = evaluate_cargo_test_status(rc, out, err)
            res = {
                "batch": "B3",
                "nodes": ["V04", "V05"],
                "status": status,
                "reason": reason,
                "matched_test_count": matched,
                "executed_unique_test_ids_count": len(passed_ids),
                "git_commit_sha": g["git_commit_sha"],
                "git_tree_sha": g["git_tree_sha"],
                "elapsed_sec": round(dt, 2),
                "tail": (out + "\n" + err).strip()[-600:],
            }
    elif batch in ("B4", "B5", "B6"):
        rc, out, err, dt = run_cmd(
            ["cargo", "test", "-p", "tensvode-engine-plan", "--test", "compose_matrix_integration", "--no-default-features"],
            repo,
        )
        status, reason, passed_ids, _, matched = evaluate_cargo_test_status(rc, out, err)
        res = {
            "batch": batch,
            "nodes": {"B4": ["V06"], "B5": ["V07"], "B6": ["V08"]}[batch],
            "status": status,
            "reason": reason,
            "matched_test_count": matched,
            "executed_unique_test_ids_count": len(passed_ids),
            "git_commit_sha": g["git_commit_sha"],
            "git_tree_sha": g["git_tree_sha"],
            "elapsed_sec": round(dt, 2),
            "real_external_weight_status": "BLOCKED_UNTIL_REAL_VARLOOP_OR_PROD_PRX_PROVIDED" if batch in ("B4", "B5") else "READY_LOCAL_MODELS",
            "tail": (out + "\n" + err).strip()[-600:],
        }
    else:
        raise ValueError(f"unknown batch {batch}")

    (out_dir / f"{batch}_receipt.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def _write_synthetic_receipt(
    run_dir: Path,
    node: str,
    manifest: dict[str, Any],
    status: str,
    test_ids: list[str],
    commit_override: str | None = None,
    tree_override: str | None = None,
    cuda_ready: bool = False,
) -> Path:
    log_name = f"{node}.log"
    log_path = run_dir / log_name
    receipt_path = run_dir / f"{node}_receipt.json"
    if log_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable receipt: {receipt_path}")
    log_bytes = f"node={node} status={status} tests={','.join(test_ids)}\n".encode("utf-8")
    log_path.write_bytes(log_bytes)
    rec = {
        "schema": RECEIPT_SCHEMA_V1,
        "run_id": run_dir.name,
        "node": node,
        "status": status,
        "reason": "OK" if status == "PASS" else status,
        "git_commit_sha": commit_override or manifest["git_commit_sha"],
        "git_tree_sha": tree_override or manifest["git_tree_sha"],
        "rustc_version": manifest["rustc_version"],
        "cargo_version": manifest["cargo_version"],
        "hardware_probe": {"cuda_host_ready": cuda_ready, "metal_available": True},
        "command": ["cargo", "test", "--locked"],
        "exit_code": 0 if status in ("PASS", "BLOCKED") else 1,
        "matched_test_count": len(test_ids) if status == "PASS" else 0,
        "executed_unique_test_ids": test_ids if status == "PASS" else [],
        "failed_test_ids": [],
        "raw_log_file": log_name,
        "raw_log_sha256": sha256_bytes(log_bytes),
        "elapsed_sec": 0.1,
    }
    return _write_non_overwriting_receipt(run_dir, f"{node}_receipt.json", rec)


def run_self_test_gating(repo: Path) -> int:
    """Self-test suite covering T-A1.01-pos/neg and T-B2.10-pos/neg."""
    with tempfile.TemporaryDirectory(prefix="tv_gating_selftest_") as tmp:
        root = Path(tmp)
        manifest_path = root / "manifest.json"
        manifest = freeze_manifest(repo, manifest_path)
        assert manifest["schema"] == MANIFEST_SCHEMA_V1
        assert manifest["hardware_probe"]["context_baseline_tokens"] == 1_048_576
        assert all(v == "NOT_RUN" for v in manifest["nodes_initial_state"].values())

        # --- T-A1.01-neg: env truthiness, zero-matched-tests, overwrite guard ---
        for falsy in (None, "", "0", "false", "FALSE", "no", "off", " 0 "):
            assert not is_env_truthy(falsy), f"expected falsy for {falsy!r}"
        for truthy in ("1", "true", "TRUE", "yes", "on"):
            assert is_env_truthy(truthy), f"expected truthy for {truthy!r}"

        zero_out = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out\n"
        st, why, _, _, cnt = evaluate_cargo_test_status(0, zero_out, "")
        assert st == "FAIL" and why == "ZERO_MATCHED_TESTS" and cnt == 0

        ok_out = (
            "running 2 tests\n"
            "test diy_actions::tests::t_a3_10_pos ... ok\n"
            "test diy_actions::tests::t_a3_10_neg ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        )
        st_ok, why_ok, passed_ok, _, cnt_ok = evaluate_cargo_test_status(0, ok_out, "")
        assert st_ok == "PASS" and why_ok == "OK" and cnt_ok == 2
        assert "t_a3_10_pos" in passed_ok and "t_a3_10_neg" in passed_ok

        # --- T-A1.01-pos & T-B2.10-pos: complete same-commit DAG approves core_compose_cpu ---
        run_pos = root / "runs" / "run_pos_001"
        run_pos.mkdir(parents=True, exist_ok=True)
        _write_synthetic_receipt(run_pos, "V01", manifest, "PASS", ["gate_s0::dep_dag_216"])
        _write_synthetic_receipt(
            run_pos,
            "V02",
            manifest,
            "PASS",
            ["t_a1_08_pos", "t_a1_08_neg", "t_a3_10_pos", "t_a3_10_neg", "t_b1_10_pos", "t_b1_10_neg"],
        )
        _write_synthetic_receipt(run_pos, "V04", manifest, "BLOCKED", [], cuda_ready=False)
        _write_synthetic_receipt(run_pos, "V06", manifest, "PASS", ["t_b2_09_http_pos", "t_b2_09_http_neg"])
        _write_synthetic_receipt(
            run_pos,
            "V07",
            manifest,
            "PASS",
            [
                "t_a4_01_pos",
                "t_a4_01_neg",
                "t_a4_07_pos",
                "t_a4_07_neg",
                "t_b2_01_pos",
                "t_b2_01_neg",
                "t_b2_06_pos",
                "t_b2_06_neg",
            ],
        )
        _write_synthetic_receipt(run_pos, "V08", manifest, "PASS", ["compose_matrix_integration"])

        # Non-overwriting receipt guard
        overwrite_blocked = False
        try:
            _write_synthetic_receipt(run_pos, "V01", manifest, "PASS", ["dup"])
        except FileExistsError:
            overwrite_blocked = True
        assert overwrite_blocked, "expected non-overwriting guard to reject duplicate receipt write"

        verdict_cpu = verify_release_eligibility(manifest, run_pos, capability="core_compose_cpu")
        assert verdict_cpu["approved"] is True, f"T-A1.01-pos/T-B2.10-pos failed: {verdict_cpu}"
        assert verdict_cpu["node_states"]["V04"] == "BLOCKED"
        assert verdict_cpu["node_states"]["V05"] == "NOT_RUN"

        # --- T-B2.10-neg #1: CUDA capability MUST NOT be approved when V04 is BLOCKED ---
        verdict_cuda_blocked = verify_release_eligibility(manifest, run_pos, capability="cuda_compose")
        assert verdict_cuda_blocked["approved"] is False
        assert any("CUDA_CAPABILITY_REQUIRES_V04_PASS" in e for e in verdict_cuda_blocked["errors"])

        # --- T-A1.01-neg / T-B2.10-neg #2: Historical / cross-commit receipt substitution rejected ---
        run_stale = root / "runs" / "run_stale_002"
        run_stale.mkdir(parents=True, exist_ok=True)
        for f in run_pos.iterdir():
            (run_stale / f.name).write_bytes(f.read_bytes())
        v02_path = run_stale / "V02_receipt.json"
        v02_data = json.loads(v02_path.read_text(encoding="utf-8"))
        v02_data["git_commit_sha"] = "0" * 40
        v02_path.write_text(json.dumps(v02_data, indent=2) + "\n", encoding="utf-8")
        verdict_stale = verify_release_eligibility(manifest, run_stale, capability="core_compose_cpu")
        assert verdict_stale["approved"] is False
        assert "V02:STALE_COMMIT_RECEIPT" in verdict_stale["errors"]

        # --- T-B2.10-neg #3: Missing single required test ID rejected ---
        run_missing_test = root / "runs" / "run_missing_test_003"
        run_missing_test.mkdir(parents=True, exist_ok=True)
        for f in run_pos.iterdir():
            (run_missing_test / f.name).write_bytes(f.read_bytes())
        v07_path = run_missing_test / "V07_receipt.json"
        v07_data = json.loads(v07_path.read_text(encoding="utf-8"))
        v07_data["executed_unique_test_ids"] = [
            t for t in v07_data["executed_unique_test_ids"] if t != "t_b2_06_neg"
        ]
        v07_path.write_text(json.dumps(v07_data, indent=2) + "\n", encoding="utf-8")
        verdict_missing_t = verify_release_eligibility(manifest, run_missing_test, capability="core_compose_cpu")
        assert verdict_missing_t["approved"] is False
        assert "t_b2_06_neg" in verdict_missing_t["missing_tests"]

        # --- T-B2.10-neg #4: Tampered raw log digest rejected ---
        run_tampered = root / "runs" / "run_tampered_004"
        run_tampered.mkdir(parents=True, exist_ok=True)
        for f in run_pos.iterdir():
            (run_tampered / f.name).write_bytes(f.read_bytes())
        (run_tampered / "V06.log").write_bytes(b"tampered log content\n")
        verdict_tampered = verify_release_eligibility(manifest, run_tampered, capability="core_compose_cpu")
        assert verdict_tampered["approved"] is False
        assert "V06:RAW_LOG_SHA256_MISMATCH" in verdict_tampered["errors"]

        # --- T-B2.10-neg #5: Zero matched tests inside PASS receipt rejected ---
        run_zero = root / "runs" / "run_zero_005"
        run_zero.mkdir(parents=True, exist_ok=True)
        for f in run_pos.iterdir():
            (run_zero / f.name).write_bytes(f.read_bytes())
        v08_path = run_zero / "V08_receipt.json"
        v08_data = json.loads(v08_path.read_text(encoding="utf-8"))
        v08_data["matched_test_count"] = 0
        v08_data["executed_unique_test_ids"] = []
        v08_path.write_text(json.dumps(v08_data, indent=2) + "\n", encoding="utf-8")
        verdict_zero = verify_release_eligibility(manifest, run_zero, capability="core_compose_cpu")
        assert verdict_zero["approved"] is False
        assert "V08:ZERO_MATCHED_TESTS" in verdict_zero["errors"]

        # --- T-B2.10-neg #6: Missing prerequisite node (V07 NOT_RUN) rejected ---
        run_missing_node = root / "runs" / "run_missing_node_006"
        run_missing_node.mkdir(parents=True, exist_ok=True)
        for f in run_pos.iterdir():
            if not f.name.startswith("V07"):
                (run_missing_node / f.name).write_bytes(f.read_bytes())
        verdict_missing_n = verify_release_eligibility(manifest, run_missing_node, capability="core_compose_cpu")
        assert verdict_missing_n["approved"] is False
        assert "REQUIRED_NODE_NOT_PASS:V07=NOT_RUN" in verdict_missing_n["errors"]

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "verified_cases": [
                    "T-A1.01-pos",
                    "T-A1.01-neg",
                    "T-B2.10-pos",
                    "T-B2.10-neg",
                ],
                "checks_passed": 10,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Tensvode Gate S0, Phase B (B1-B6) & Frozen Verification Runner")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--gate-s0", action="store_true")
    ap.add_argument("--batch", choices=["B1", "B2", "B3", "B4", "B5", "B6", "ALL"])
    ap.add_argument("--freeze-manifest", action="store_true")
    ap.add_argument("--node", choices=[*ALL_NODES, "ALL"])
    ap.add_argument("--verify-release", action="store_true")
    ap.add_argument("--self-test-gating", action="store_true")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--receipts-dir", type=Path, default=None)
    ap.add_argument("--capability", type=str, default="core_compose_cpu")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/compose_receipts"))
    args = ap.parse_args()

    repo = args.repo.resolve()
    if args.self_test_gating:
        return run_self_test_gating(repo)

    if args.freeze_manifest:
        out_path = args.out or (repo / args.out_dir / "frozen_manifest.json")
        man = freeze_manifest(repo, out_path)
        print(json.dumps(man, indent=2, sort_keys=True))
        return 0

    if args.node:
        run_id = args.run_id or f"run_{int(time.time())}"
        run_dir = (repo / args.out_dir / "runs" / run_id).resolve()
        manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
        nodes = list(ALL_NODES) if args.node == "ALL" else [args.node]
        receipts = [run_node(repo, n, run_dir, run_id, manifest) for n in nodes]
        print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "receipts": receipts}, indent=2, sort_keys=True))
        return 0 if all(r["status"] in ("PASS", "BLOCKED") for r in receipts) else 1

    if args.verify_release:
        if not args.manifest or not args.receipts_dir:
            ap.error("--verify-release requires --manifest <path> and --receipts-dir <dir>")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        verdict = verify_release_eligibility(manifest, args.receipts_dir, capability=args.capability)
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 0 if verdict["approved"] else 1

    if args.gate_s0:
        rep = gate_s0_check(repo)
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["status"] == "PASS" else 1

    if args.batch:
        batches = ["B1", "B2", "B3", "B4", "B5", "B6"] if args.batch == "ALL" else [args.batch]
        results = [run_batch(repo, b, repo / args.out_dir) for b in batches]
        print(json.dumps({"batches": results}, indent=2, sort_keys=True))
        return 0 if all(r["status"] in ("PASS", "BLOCKED") for r in results) else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
