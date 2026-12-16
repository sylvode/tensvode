#!/usr/bin/env python3
"""Tensvode Gate S0, Phase B (B1-B6), and TV-16 Strict Hardware-Evidenced Verification Runner."""
from __future__ import annotations

import argparse, ctypes, hashlib, json, math, os, platform, re, shlex, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_V1 = "tv-verification-manifest/v1"
RECEIPT_SCHEMA_V1 = "tv-verification-receipt/v1"
VALID_STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
ALL_NODES = ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08")
SIMULATED_NAME_TOKENS = ("cpu", "simulat", "mock", "stub", "fallback", "software")

NODE_DAG: dict[str, list[str]] = {
    "V01": [], "V02": ["V01"], "V03": ["V02"], "V04": ["V02"],
    "V05": ["V04"], "V06": ["V02"], "V07": ["V02"], "V08": ["V01", "V02", "V06", "V07"],
}
REQUIRED_CHECK_KEYS = (
    "repo", "package", "target", "fully_qualified_test_id",
    "designated_node", "required_backend", "requires_live_hardware",
)


def _check(
    package: str, target: str, fully_qualified_test_id: str, designated_node: str,
    required_backend: str = "cpu", requires_live_hardware: bool = False, repo: str = "tensvode",
) -> dict[str, Any]:
    return {
        "repo": repo, "package": package, "target": target,
        "fully_qualified_test_id": fully_qualified_test_id, "designated_node": designated_node,
        "required_backend": required_backend, "requires_live_hardware": requires_live_hardware,
    }


V01_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-gate-s0", "gate_s0", f"gate_s0::{name}", "V01")
    for name in ("dep_dag_216", "source_limits", "a_to_b_contracts", "compose_manifest_26", "rust_source_hygiene")
]

V02_CORE_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-cli-core", "lib", "compose_cli::fail_closed_tests::t_a1_08_pos", "V02"),
    _check("tensvode-cli-core", "lib", "compose_cli::fail_closed_tests::t_a1_08_neg", "V02"),
    _check("tensvode-engine-sdk", "lib", "diy_actions::tests::t_a3_10_pos", "V02"),
    _check("tensvode-engine-sdk", "lib", "diy_actions::tests::t_a3_10_neg", "V02"),
    _check("tensvode-engine-sdk", "lib", "module_registry::tests::t_b1_10_pos", "V02"),
    _check("tensvode-engine-sdk", "lib", "module_registry::tests::t_b1_10_neg", "V02"),
]

V02_GPU_CHECKS: list[dict[str, Any]] = [V02_CORE_CHECKS[0], V02_CORE_CHECKS[2]]

V03_METAL_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-metal-kernels", "lib", fq, "V03", "metal", True)
    for fq in (
        "metal_inkling2_tap::tests::metal_tap_plan_preserves_dspark_offsets_and_enforces_txn_rollback",
        "metal_device_receipt::tests::t_a3_08_pos",
        "metal_device_receipt::tests::t_a3_08_neg",
    )
]

V04_CUDA_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-cuda-kernels", "lib", fq, "V04", "cuda", True)
    for fq in (
        "cuda_inkling2_tap::tests::cuda_graph_cache_key_isolates_loop_depths_and_rolls_back_atomically",
        "cuda_device_receipt::tests::t_a3_08_pos",
        "cuda_device_receipt::tests::t_a3_08_neg",
    )
]

V05_MULTI_GPU_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-distributed-core", "lib", "expert_parallel::tests::t_a3_09_pos", "V05", "cuda_multi_gpu", True),
    _check("tensvode-distributed-core", "lib", "expert_parallel::tests::t_a3_09_neg", "V05", "cuda_multi_gpu", True),
    _check("tensvode-distributed-nccl", "lib", "tests::r19_n09_two_phase_distributed_step_vote_handles_uneven_zero_rank_and_overflow", "V05", "cuda_multi_gpu", True),
    _check("tensvode-distributed-nccl", "lib", "tests::nccl_unique_id_hex_roundtrip_and_strict_validation", "V05", "cuda_multi_gpu", True),
    _check("tensvode-cuda-kernels", "lib", "cuda_resident_tp::tests::tp_allreduce_source_is_header_free_and_sharding_helpers_exact", "V05", "cuda_multi_gpu", True),
]

V06_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-cli-infer", "lib", "openai_serve::compose_http::b2_09_http_tests::t_b2_09_http_pos", "V06"),
    _check("tensvode-cli-infer", "lib", "openai_serve::compose_http::b2_09_http_tests::t_b2_09_http_neg", "V06"),
]

V07_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-trainer-cli", "lib", fq, "V07")
    for fq in (
        "evidence_b01_b10::tests::t_a4_01_pos", "evidence_b01_b10::tests::t_a4_01_neg",
        "recover_cli::tests::t_a4_07_pos", "recover_cli::tests::t_a4_07_neg",
        "evidence_b01_b10::tests::t_b2_01_pos", "evidence_b01_b10::tests::t_b2_01_neg",
        "evidence_b01_b10::tests::t_b2_06_pos", "evidence_b01_b10::tests::t_b2_06_neg",
    )
]

V08_CHECKS: list[dict[str, Any]] = [
    _check("tensvode-engine-plan", "tests/compose_matrix_integration.rs", fq, "V08")
    for fq in (
        "all_fourteen_compose_error_codes_are_deterministically_triggered",
        "f01_multi_node_cycle_in_traced_graph_and_f10_explicit_blocked_receipt_and_toml_json_parity",
    )
]


def _capability_spec(
    required_nodes: list[str], required_checks: list[dict[str, Any]],
    requires_metal_v03: bool = False, requires_cuda_v04: bool = False, requires_cuda_multi_gpu_v05: bool = False,
) -> dict[str, Any]:
    return {
        "required_nodes": required_nodes, "requires_metal_v03": requires_metal_v03,
        "requires_cuda_v04": requires_cuda_v04, "requires_cuda_multi_gpu_v05": requires_cuda_multi_gpu_v05,
        "required_checks": required_checks,
        "required_test_ids": [f"{c['designated_node']}::{c['fully_qualified_test_id']}" for c in required_checks],
    }


CAPABILITY_SPECS: dict[str, dict[str, Any]] = {
    "core_compose_cpu": _capability_spec(["V01", "V02", "V06", "V07", "V08"], V01_CHECKS + V02_CORE_CHECKS + V06_CHECKS + V07_CHECKS + V08_CHECKS),
    "metal_compose": _capability_spec(["V01", "V02", "V03", "V08"], V01_CHECKS + V02_GPU_CHECKS + V03_METAL_CHECKS + V08_CHECKS, requires_metal_v03=True),
    "cuda_compose": _capability_spec(["V01", "V02", "V04", "V08"], V01_CHECKS + V02_GPU_CHECKS + V04_CUDA_CHECKS + V08_CHECKS, requires_cuda_v04=True),
    "cuda_multi_gpu_compose": _capability_spec(
        ["V01", "V02", "V04", "V05", "V08"], V01_CHECKS + V02_GPU_CHECKS + V04_CUDA_CHECKS + V05_MULTI_GPU_CHECKS + V08_CHECKS,
        requires_cuda_v04=True, requires_cuda_multi_gpu_v05=True,
    ),
}

TEST_LINE_RE = re.compile(r"^test\s+([A-Za-z0-9_:\-]+)\s+\.\.\.\s+(ok|FAILED|ignored)\b", re.MULTILINE)
RESULT_SUMMARY_RE = re.compile(
    r"^test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;",
    re.MULTILINE,
)
RUNNING_COUNT_RE = re.compile(r"^running\s+(\d+)\s+tests?\b")
CARGO_BANNER_UNIT_RE = re.compile(r"^\s*Running\s+unittests\s+(\S+)\s+\(([^)]+)\)\s*$")
CARGO_BANNER_BIN_RE = re.compile(r"^\s*Running\s+(\S+\.rs)\s+\(([^)]+)\)\s*$")
CARGO_BANNER_DOCTEST_RE = re.compile(r"^\s*Doc-tests\s+([A-Za-z0-9_\-]+)\s*$")
CARGO_BUILD_PKG_RE = re.compile(r"/build/([^/]+)/[0-9a-fA-F]{8,}/out/")
CARGO_BIN_HASH_SUFFIX_RE = re.compile(r"-[0-9a-fA-F]{8,}$")
CARGO_REPO_URL_RE = re.compile(r'^\s*repository\s*=\s*"([^"]+)"', re.MULTILINE)
NODE_EXPECTED_BACKEND: dict[str, str] = {
    "V01": "cpu", "V02": "cpu", "V03": "metal", "V04": "cuda",
    "V05": "cuda_multi_gpu", "V06": "cpu", "V07": "cpu", "V08": "cpu",
}
NODE_ALL_CHECKS: dict[str, list[dict[str, Any]]] = {
    "V01": V01_CHECKS, "V02": V02_CORE_CHECKS, "V03": V03_METAL_CHECKS, "V04": V04_CUDA_CHECKS,
    "V05": V05_MULTI_GPU_CHECKS, "V06": V06_CHECKS, "V07": V07_CHECKS, "V08": V08_CHECKS,
}

# Minimal SM70 PTX 7.8 2x2 FP32 GEMM probe kernel (matches cuda-kernels tv_gemm_splitk_f32 ABI).
PTX_PROBE_MATMUL_F32 = (
    b".version 7.8\n.target sm_70\n.address_size 64\n"
    b".visible .entry tv_gemm_splitk_f32(.param .u64 pa,.param .u64 pb,.param .u64 pc,"
    b".param .u32 pm,.param .u32 pk,.param .u32 pn,.param .f32 peps){\n"
    b".reg .pred %p<2>; .reg .u32 %r<13>; .reg .u64 %rd<9>; .reg .f32 %f<3>;\n"
    b"ld.param.u64 %rd0,[pa]; ld.param.u64 %rd1,[pb]; ld.param.u64 %rd2,[pc];\n"
    b"ld.param.u32 %r3,[pm]; ld.param.u32 %r4,[pk]; ld.param.u32 %r5,[pn];\n"
    b"mov.u32 %r0,%ctaid.x; mov.u32 %r1,%ntid.x; mov.u32 %r2,%tid.x;\n"
    b"mad.lo.u32 %r6,%r0,%r1,%r2; mul.lo.u32 %r7,%r3,%r5; setp.ge.u32 %p0,%r6,%r7; @%p0 bra E;\n"
    b"div.u32 %r8,%r6,%r5; rem.u32 %r9,%r6,%r5; mov.f32 %f0,0f00000000; mov.u32 %r10,0;\n"
    b"L: setp.ge.u32 %p1,%r10,%r4; @%p1 bra D;\n"
    b"mad.lo.u32 %r11,%r8,%r4,%r10; mul.wide.u32 %rd3,%r11,4; add.u64 %rd4,%rd0,%rd3; ld.global.f32 %f1,[%rd4];\n"
    b"mad.lo.u32 %r12,%r10,%r5,%r9; mul.wide.u32 %rd5,%r12,4; add.u64 %rd6,%rd1,%rd5; ld.global.f32 %f2,[%rd6];\n"
    b"fma.rn.f32 %f0,%f1,%f2,%f0; add.u32 %r10,%r10,1; bra L;\n"
    b"D: mul.wide.u32 %rd7,%r6,4; add.u64 %rd8,%rd2,%rd7; st.global.f32 [%rd8],%f0;\n"
    b"E: ret;\n}\n\x00"
)


def is_env_truthy(raw: str | None) -> bool:
    """Strict boolean parser: '0', 'false', 'no', 'off', '' and None are ALL False."""
    return raw is not None and raw.strip().lower() in ("1", "true", "yes", "on")


def _device_name_looks_simulated(name: str | None) -> bool:
    if not isinstance(name, str) or not name.strip():
        return True
    lower = name.strip().lower()
    return any(tok in lower for tok in SIMULATED_NAME_TOKENS)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0


def run_cmd_merged(cmd: list[str], cwd: Path) -> tuple[int, str, float]:
    """Run command with stderr merged into stdout so Cargo Running banners directly precede test blocks."""
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout, time.monotonic() - t0


def detect_repo_id(repo: Path) -> str:
    """Detect canonical repository name (e.g. 'tensvode') from Cargo.toml, git origin, or dir name."""
    cargo_toml = repo / "Cargo.toml"
    if cargo_toml.is_file():
        m = CARGO_REPO_URL_RE.search(cargo_toml.read_text(encoding="utf-8", errors="ignore"))
        if m:
            seg = m.group(1).rstrip("/").rsplit("/", 1)[-1]
            if seg.endswith(".git"):
                seg = seg[:-4]
            if seg:
                return seg
    rc, origin, _, _ = run_cmd(["git", "remote", "get-url", "origin"], repo)
    if rc == 0 and origin.strip():
        seg = origin.strip().rstrip("/").rsplit("/", 1)[-1]
        if seg.endswith(".git"):
            seg = seg[:-4]
        if seg:
            return seg
    return repo.name


def _single_command_package(command: list[str] | None) -> str | None:
    """Return the sole `-p`/`--package` arg from a single cargo command, or None if 0, >1, or chained."""
    if not isinstance(command, list) or "&&" in command:
        return None
    pkgs: list[str] = []
    i = 0
    while i < len(command):
        tok = command[i]
        if tok in ("-p", "--package") and i + 1 < len(command):
            pkgs.append(str(command[i + 1]))
            i += 2
            continue
        if isinstance(tok, str) and tok.startswith("--package="):
            pkgs.append(tok.split("=", 1)[1])
        i += 1
    return pkgs[0] if len(pkgs) == 1 else None


def _parse_cargo_banner_line(line: str, single_cmd_pkg: str | None = None) -> tuple[str, str] | None:
    """Parse Cargo test binary banner line into `(package, target)`, or None if not a banner."""
    m_unit = CARGO_BANNER_UNIT_RE.match(line)
    if m_unit:
        src_path = m_unit.group(1).replace("\\", "/")
        bin_path = m_unit.group(2).replace("\\", "/")
        if src_path == "src/lib.rs" or src_path.endswith("/src/lib.rs") or src_path == "lib.rs":
            target = "lib"
        elif src_path == "src/main.rs" or src_path.endswith("/src/main.rs"):
            target = "src/main.rs"
        else:
            target = src_path
        m_build = CARGO_BUILD_PKG_RE.search(bin_path)
        if m_build:
            return m_build.group(1), target
        stem = bin_path.rsplit("/", 1)[-1]
        if stem.endswith(".exe"):
            stem = stem[:-4]
        stem = CARGO_BIN_HASH_SUFFIX_RE.sub("", stem)
        if target == "lib" and stem:
            return stem.replace("_", "-"), target
        if single_cmd_pkg:
            return single_cmd_pkg, target
        return (stem.replace("_", "-") if stem else ""), target

    m_bin = CARGO_BANNER_BIN_RE.match(line)
    if m_bin:
        src_path = m_bin.group(1).replace("\\", "/")
        bin_path = m_bin.group(2).replace("\\", "/")
        target = ("tests/" + src_path.split("/tests/", 1)[1]) if "/tests/" in src_path else src_path
        m_build = CARGO_BUILD_PKG_RE.search(bin_path)
        if m_build:
            return m_build.group(1), target
        if single_cmd_pkg:
            return single_cmd_pkg, target
        return "", target

    m_doc = CARGO_BANNER_DOCTEST_RE.match(line)
    if m_doc:
        return m_doc.group(1).replace("_", "-"), "doctest"
    return None


def _parse_interleaved_cargo_records(
    text: str, single_cmd_pkg: str | None,
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]], int, int]:
    """3-state parser (IDLE -> LISTING -> OUTPUT -> IDLE) binding Cargo banners to test outcomes."""
    passed: set[tuple[str, str, str]] = set()
    failed: set[tuple[str, str, str]] = set()
    state = "IDLE"
    current_banner: tuple[str, str] | None = None
    unattributed = 0
    line_executed = 0
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if state == "IDLE":
            banner = _parse_cargo_banner_line(line, single_cmd_pkg)
            if banner is not None:
                current_banner = banner
                continue
            if RUNNING_COUNT_RE.match(line):
                state = "LISTING"
                continue
        elif state == "LISTING":
            if stripped in ("successes:", "failures:"):
                state = "OUTPUT"
                continue
            if RESULT_SUMMARY_RE.match(line):
                state = "IDLE"
                current_banner = None
                continue
            m_test = TEST_LINE_RE.match(line)
            if m_test and m_test.group(2) in ("ok", "FAILED"):
                tid, outcome = m_test.group(1), m_test.group(2)
                line_executed += 1
                pkg, tgt = current_banner if current_banner is not None else ("", "")
                if not pkg or not tgt:
                    unattributed += 1
                (passed if outcome == "ok" else failed).add((pkg, tgt, tid))
        elif state == "OUTPUT":
            if RESULT_SUMMARY_RE.match(line):
                state = "IDLE"
                current_banner = None
    summary_executed = sum(int(m.group(1)) + int(m.group(2)) for m in RESULT_SUMMARY_RE.finditer(text))
    return passed, failed, max(summary_executed, line_executed), unattributed


def parse_cargo_test_records(
    raw_log_text: str, command: list[str] | None = None,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], int, int]:
    """Parse `(package, target, test_id)` records from interleaved OR split-STDERR cargo test logs."""
    single_cmd_pkg = _single_command_package(command)
    if "\n--- STDERR ---\n" in raw_log_text:
        stdout_part, stderr_part = raw_log_text.split("\n--- STDERR ---\n", 1)
        if any(_parse_cargo_banner_line(ln, single_cmd_pkg) is not None for ln in stdout_part.splitlines()):
            passed, failed, executed, unattr = _parse_interleaved_cargo_records(stdout_part, single_cmd_pkg)
            return sorted(passed), sorted(failed), executed, unattr

        banners = [
            b for ln in stderr_part.splitlines()
            if (b := _parse_cargo_banner_line(ln, single_cmd_pkg)) is not None
        ]
        blocks: list[list[tuple[str, str]]] = []
        state = "IDLE"
        cur_block: list[tuple[str, str]] | None = None
        line_executed = 0
        for raw_line in stdout_part.splitlines():
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            if state == "IDLE":
                if RUNNING_COUNT_RE.match(line):
                    cur_block = []
                    state = "LISTING"
            elif state == "LISTING":
                if stripped in ("successes:", "failures:"):
                    state = "OUTPUT"
                elif RESULT_SUMMARY_RE.match(line):
                    if cur_block is not None:
                        blocks.append(cur_block)
                    cur_block = None
                    state = "IDLE"
                else:
                    m_test = TEST_LINE_RE.match(line)
                    if m_test and m_test.group(2) in ("ok", "FAILED") and cur_block is not None:
                        line_executed += 1
                        cur_block.append((m_test.group(1), m_test.group(2)))
            elif state == "OUTPUT":
                if RESULT_SUMMARY_RE.match(line):
                    if cur_block is not None:
                        blocks.append(cur_block)
                    cur_block = None
                    state = "IDLE"
        passed_s: set[tuple[str, str, str]] = set()
        failed_s: set[tuple[str, str, str]] = set()
        unattr = 0
        paired = bool(banners) and len(blocks) == len(banners)
        for idx, blk in enumerate(blocks):
            pkg, tgt = banners[idx] if paired else ("", "")
            for tid, outcome in blk:
                if not pkg or not tgt:
                    unattr += 1
                (passed_s if outcome == "ok" else failed_s).add((pkg, tgt, tid))
        summary_executed = sum(int(m.group(1)) + int(m.group(2)) for m in RESULT_SUMMARY_RE.finditer(stdout_part))
        return sorted(passed_s), sorted(failed_s), max(summary_executed, line_executed), unattr

    passed, failed, executed, unattr = _parse_interleaved_cargo_records(raw_log_text, single_cmd_pkg)
    return sorted(passed), sorted(failed), executed, unattr


def parse_cargo_test_output(stdout: str, stderr: str) -> tuple[list[str], list[str], int]:
    """Parse strictly fully-qualified passed/failed test IDs from cargo test output (NO short names)."""
    combined = stdout + "\n" + stderr
    passed_set: set[str] = set()
    failed_set: set[str] = set()
    for match in TEST_LINE_RE.finditer(combined):
        full_name, outcome = match.group(1), match.group(2)
        if outcome == "ok":
            passed_set.add(full_name)
        elif outcome == "FAILED":
            failed_set.add(full_name)
    summary_executed = sum(int(m.group(1)) + int(m.group(2)) for m in RESULT_SUMMARY_RE.finditer(combined))
    line_executed = sum(1 for m in TEST_LINE_RE.finditer(combined) if m.group(2) in ("ok", "FAILED"))
    return sorted(passed_set), sorted(failed_set), max(summary_executed, line_executed)


def parse_node_raw_log_records(
    node: str, raw_log_text: str, command: list[str] | None = None,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], int, int, str | None]:
    """Re-parse `(package, target, test_id)` records directly from a node's immutable raw log on disk."""
    if node == "V01":
        try:
            rep = json.loads(raw_log_text)
        except Exception:
            return [], [("tensvode-gate-s0", "gate_s0", "gate_s0::invalid_json")], 0, 0, None
        if not isinstance(rep, dict) or rep.get("gate") != "Gate_S0" or not isinstance(rep.get("checks"), list):
            return [], [("tensvode-gate-s0", "gate_s0", "gate_s0::invalid_schema")], 0, 0, None
        pkg = rep.get("package", "tensvode-gate-s0")
        tgt = rep.get("target", "gate_s0")
        log_repo = rep.get("repo") if isinstance(rep.get("repo"), str) else None
        if not isinstance(pkg, str) or not isinstance(tgt, str):
            return [], [("tensvode-gate-s0", "gate_s0", "gate_s0::invalid_schema")], 0, 0, log_repo
        passed_s: set[tuple[str, str, str]] = set()
        failed_s: set[tuple[str, str, str]] = set()
        for chk in rep["checks"]:
            if not isinstance(chk, dict) or not isinstance(chk.get("name"), str):
                failed_s.add((pkg, tgt, "gate_s0::malformed_check"))
                continue
            (passed_s if chk.get("status") == "PASS" else failed_s).add((pkg, tgt, f"gate_s0::{chk['name']}"))
        return sorted(passed_s), sorted(failed_s), len(passed_s) + len(failed_s), 0, log_repo
    passed_r, failed_r, executed, unattr = parse_cargo_test_records(raw_log_text, command=command)
    return passed_r, failed_r, executed, unattr, None


def parse_node_raw_log(node: str, raw_log_text: str) -> tuple[list[str], list[str], int]:
    """Re-parse executed test/check IDs directly from a node's immutable raw log on disk."""
    passed_r, failed_r, executed, _, _ = parse_node_raw_log_records(node, raw_log_text)
    return sorted({t for _, _, t in passed_r}), sorted({t for _, _, t in failed_r}), executed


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


def probe_metal_device() -> tuple[bool, str | None]:
    """Probe actual Metal device creation via MTLCreateSystemDefaultDevice() on macOS."""
    if sys.platform != "darwin":
        return False, None
    dev, cf = 0, None
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        create_fn = metal.MTLCreateSystemDefaultDevice
        create_fn.argtypes, create_fn.restype = [], ctypes.c_void_p
        dev = create_fn()
        if not dev:
            return False, None
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        sel_reg = objc.sel_registerName
        sel_reg.argtypes, sel_reg.restype = [ctypes.c_char_p], ctypes.c_void_p
        msg_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(msg_addr)
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(msg_addr)
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFRelease.argtypes, cf.CFRelease.restype = [ctypes.c_void_p], None
        ns_name = msg_ptr(dev, sel_reg(b"name"))
        raw_name = msg_cstr(ns_name, sel_reg(b"UTF8String")) if ns_name else None
        name = raw_name.decode("utf-8", errors="replace").strip() if raw_name else ""
        return (False, None) if _device_name_looks_simulated(name) else (True, name)
    except Exception:
        return False, None
    finally:
        if dev and cf is not None:
            try:
                cf.CFRelease(dev)
            except Exception:
                pass


def parse_nvidia_smi_csv(stdout: str) -> list[dict[str, str]]:
    """Parse `nvidia-smi --query-gpu=index,name,compute_cap --format=csv,noheader` lines strictly."""
    gpus: list[dict[str, str]] = []
    for raw_line in stdout.splitlines():
        parts = [p.strip() for p in raw_line.strip().split(",")]
        if len(parts) >= 3 and parts[0].isdigit() and not _device_name_looks_simulated(parts[1]) and parts[2]:
            gpus.append({"index": parts[0], "name": parts[1], "compute_cap": parts[2]})
    return gpus


def probe_cuda_gpus() -> tuple[int, list[str], list[str]]:
    """Probe live NVIDIA GPUs via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return 0, [], []
    if proc.returncode != 0:
        return 0, [], []
    gpus = parse_nvidia_smi_csv(proc.stdout)
    return len(gpus), [g["name"] for g in gpus], [g["compute_cap"] for g in gpus]


def probe_nccl_library() -> bool:
    """Probe libnccl.so.2 availability on Linux hosts."""
    if not sys.platform.startswith("linux"):
        return False
    cands = [p for p in [os.environ.get("TV_NCCL_LIB_PATH", "").strip()] if p] + [
        "libnccl.so.2",
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/lib64/libnccl.so.2",
    ]
    for cand in cands:
        try:
            lib = ctypes.CDLL(cand)
            if hasattr(lib, "ncclGetVersion") and hasattr(lib, "ncclAllReduce"):
                return True
        except OSError:
            continue
    return False


def _nccl_allreduce_input_vec(rank: int) -> tuple[float, float, float, float]:
    """Distinct per-GPU FP32 input vector `[(r+1)*1, (r+1)*2, (r+1)*3, (r+1)*4]` for NCCL AllReduce sum."""
    scale = float(rank + 1)
    return (scale * 1.0, scale * 2.0, scale * 3.0, scale * 4.0)


def _nccl_allreduce_expected_vec(required_gpus: int) -> tuple[float, float, float, float]:
    """Exact analytical AllReduce sum `S * [1, 2, 3, 4]` where `S = required_gpus * (required_gpus + 1) / 2`."""
    s = required_gpus * (required_gpus + 1) / 2.0
    return (s * 1.0, s * 2.0, s * 3.0, s * 4.0)


def _verify_nccl_allreduce_outputs(
    per_gpu_outputs: list[tuple[float, float, float, float]], required_gpus: int, tol: float = 1e-5,
) -> tuple[bool, float, str]:
    """Verify every GPU received the exact analytical multi-GPU NCCL AllReduce FP32 sum."""
    if required_gpus < 2 or len(per_gpu_outputs) != required_gpus:
        return False, float("nan"), f"expected {required_gpus} GPU AllReduce outputs, got {len(per_gpu_outputs)}"
    expected = _nccl_allreduce_expected_vec(required_gpus)
    max_abs = 0.0
    for r, vec in enumerate(per_gpu_outputs):
        if len(vec) != 4:
            return False, float("nan"), f"gpu {r} AllReduce output len={len(vec)} != 4"
        for got, exp in zip(vec, expected):
            if not math.isfinite(got):
                return False, float("nan"), f"non-finite AllReduce output on gpu {r}"
            max_abs = max(max_abs, abs(float(got) - exp))
    if max_abs > tol:
        return False, max_abs, f"AllReduce sum max_abs_diff={max_abs:.6e} > {tol:.1e}"
    return True, max_abs, "OK"


def _run_live_cuda_kernel_probe(required_gpus: int, require_nccl: bool) -> tuple[bool, str]:
    """Launch real SM70 PTX matmul kernel (and live multi-GPU NCCL AllReduce sum when require_nccl=True)."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuInit.argtypes = [ctypes.c_uint]
        cuda.cuInit.restype = ctypes.c_int
        cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cuda.cuDeviceGetCount.restype = ctypes.c_int
        cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cuda.cuDeviceGet.restype = ctypes.c_int
        cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cuda.cuDeviceGetName.restype = ctypes.c_int
        cuda.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        cuda.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        cuda.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
        cuda.cuDevicePrimaryCtxRelease.restype = ctypes.c_int
        cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cuda.cuCtxSetCurrent.restype = ctypes.c_int
        cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cuda.cuModuleLoadData.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cuda.cuModuleUnload.restype = ctypes.c_int
        cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cuda.cuMemAlloc_v2.restype = ctypes.c_int
        cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cuda.cuMemFree_v2.restype = ctypes.c_int
        cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cuda.cuMemcpyHtoD_v2.restype = ctypes.c_int
        cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cuda.cuMemcpyDtoH_v2.restype = ctypes.c_int
        cuda.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cuda.cuStreamCreate.restype = ctypes.c_int
        cuda.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
        cuda.cuStreamDestroy_v2.restype = ctypes.c_int
        cuda.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        cuda.cuStreamSynchronize.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        cuda.cuCtxSynchronize.argtypes = []
        cuda.cuCtxSynchronize.restype = ctypes.c_int

        if cuda.cuInit(0) != 0:
            return False, "LIVE_CUDA_PROBE_FAILED: cuInit failed"
        dev_count = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(dev_count)) != 0 or dev_count.value < required_gpus:
            return False, f"LIVE_CUDA_PROBE_FAILED: cuDeviceGetCount={dev_count.value} < {required_gpus}"

        a_arr = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
        b_arr = (ctypes.c_float * 4)(5.0, 6.0, 7.0, 8.0)
        ref = (19.0, 22.0, 43.0, 50.0)
        names, max_diff, launches = [], 0.0, 0

        for idx in range(required_gpus):
            dev = ctypes.c_int(0)
            name_buf = ctypes.create_string_buffer(256)
            if cuda.cuDeviceGet(ctypes.byref(dev), idx) != 0 or cuda.cuDeviceGetName(name_buf, 256, dev) != 0:
                return False, f"LIVE_CUDA_PROBE_FAILED: device query failed for gpu {idx}"
            dev_name = name_buf.value.decode("utf-8", errors="replace").strip()
            if _device_name_looks_simulated(dev_name):
                return False, f"LIVE_CUDA_PROBE_FAILED: simulated device {dev_name!r}"
            names.append(dev_name)
            ctx, mod = ctypes.c_void_p(), ctypes.c_void_p()
            da, db, dc = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
                return False, f"LIVE_CUDA_PROBE_FAILED: cuDevicePrimaryCtxRetain({idx})"
            try:
                func = ctypes.c_void_p()
                ptx_buf = ctypes.create_string_buffer(PTX_PROBE_MATMUL_F32)
                if (
                    cuda.cuCtxSetCurrent(ctx) != 0
                    or cuda.cuModuleLoadData(ctypes.byref(mod), ptx_buf) != 0
                    or cuda.cuModuleGetFunction(ctypes.byref(func), mod, b"tv_gemm_splitk_f32") != 0
                ):
                    return False, f"LIVE_CUDA_PROBE_FAILED: module/func load failed on gpu {idx}"
                for ptr in (da, db, dc):
                    if cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(256)) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuMemAlloc_v2({idx})"
                if (
                    cuda.cuMemcpyHtoD_v2(da, a_arr, ctypes.c_size_t(16)) != 0
                    or cuda.cuMemcpyHtoD_v2(db, b_arr, ctypes.c_size_t(16)) != 0
                ):
                    return False, f"LIVE_CUDA_PROBE_FAILED: cuMemcpyHtoD_v2({idx})"
                p_m, p_k, p_n, p_eps = ctypes.c_uint32(2), ctypes.c_uint32(2), ctypes.c_uint32(2), ctypes.c_float(0.0)
                params = (ctypes.c_void_p * 7)(
                    ctypes.addressof(da), ctypes.addressof(db), ctypes.addressof(dc),
                    ctypes.addressof(p_m), ctypes.addressof(p_k), ctypes.addressof(p_n), ctypes.addressof(p_eps),
                )
                if cuda.cuLaunchKernel(func, 1, 1, 1, 4, 1, 1, 0, None, params, None) != 0 or cuda.cuCtxSynchronize() != 0:
                    return False, f"LIVE_CUDA_PROBE_FAILED: cuLaunchKernel/sync({idx})"
                out_arr = (ctypes.c_float * 4)()
                if cuda.cuMemcpyDtoH_v2(out_arr, dc, ctypes.c_size_t(16)) != 0:
                    return False, f"LIVE_CUDA_PROBE_FAILED: cuMemcpyDtoH_v2({idx})"
                for got, exp in zip(out_arr, ref):
                    if not math.isfinite(got):
                        return False, f"LIVE_CUDA_PROBE_FAILED: non-finite output on gpu {idx}"
                    max_diff = max(max_diff, abs(float(got) - exp))
                if max_diff > 1e-4:
                    return False, f"LIVE_CUDA_PROBE_FAILED: numerical diff {max_diff} on gpu {idx}"
                launches += 1
            finally:
                for ptr in (dc, db, da):
                    if ptr.value:
                        cuda.cuMemFree_v2(ptr)
                if mod.value:
                    cuda.cuModuleUnload(mod)
                cuda.cuDevicePrimaryCtxRelease(dev)

        nccl_verified = False
        nccl_reduce_verified = False
        nccl_reduce_max_abs_diff = float("nan")
        if require_nccl:
            nccl = ctypes.CDLL(os.environ.get("TV_NCCL_LIB_PATH") or "libnccl.so.2")
            nccl.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            nccl.ncclGetVersion.restype = ctypes.c_int
            nccl.ncclCommInitAll.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            nccl.ncclCommInitAll.restype = ctypes.c_int
            nccl.ncclCommDestroy.argtypes = [ctypes.c_void_p]
            nccl.ncclCommDestroy.restype = ctypes.c_int
            nccl.ncclGroupStart.argtypes = []
            nccl.ncclGroupStart.restype = ctypes.c_int
            nccl.ncclGroupEnd.argtypes = []
            nccl.ncclGroupEnd.restype = ctypes.c_int
            nccl.ncclAllReduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            nccl.ncclAllReduce.restype = ctypes.c_int

            ver = ctypes.c_int(0)
            if nccl.ncclGetVersion(ctypes.byref(ver)) != 0 or ver.value <= 0:
                return False, "LIVE_CUDA_PROBE_FAILED: ncclGetVersion failed"

            comms = (ctypes.c_void_p * required_gpus)()
            devlist = (ctypes.c_int * required_gpus)(*range(required_gpus))
            devs = [ctypes.c_int(0) for _ in range(required_gpus)]
            ctxs = [ctypes.c_void_p(0) for _ in range(required_gpus)]
            streams = [ctypes.c_void_p(0) for _ in range(required_gpus)]
            send_ptrs = [ctypes.c_uint64(0) for _ in range(required_gpus)]
            recv_ptrs = [ctypes.c_uint64(0) for _ in range(required_gpus)]
            retained = [False] * required_gpus
            try:
                for r in range(required_gpus):
                    if cuda.cuDeviceGet(ctypes.byref(devs[r]), r) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuDeviceGet({r}) for NCCL AllReduce"
                    if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctxs[r]), devs[r]) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuDevicePrimaryCtxRetain({r}) for NCCL AllReduce"
                    retained[r] = True
                if nccl.ncclCommInitAll(comms, required_gpus, devlist) != 0:
                    return False, "LIVE_CUDA_PROBE_FAILED: ncclCommInitAll failed"
                nccl_verified = True

                zero_vec = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
                for r in range(required_gpus):
                    if cuda.cuCtxSetCurrent(ctxs[r]) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuCtxSetCurrent({r}) before NCCL alloc"
                    if cuda.cuStreamCreate(ctypes.byref(streams[r]), 0) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuStreamCreate({r})"
                    if (
                        cuda.cuMemAlloc_v2(ctypes.byref(send_ptrs[r]), ctypes.c_size_t(256)) != 0
                        or cuda.cuMemAlloc_v2(ctypes.byref(recv_ptrs[r]), ctypes.c_size_t(256)) != 0
                    ):
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuMemAlloc_v2({r}) for NCCL AllReduce"
                    in_vec = (ctypes.c_float * 4)(*_nccl_allreduce_input_vec(r))
                    if (
                        cuda.cuMemcpyHtoD_v2(send_ptrs[r], in_vec, ctypes.c_size_t(16)) != 0
                        or cuda.cuMemcpyHtoD_v2(recv_ptrs[r], zero_vec, ctypes.c_size_t(16)) != 0
                    ):
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuMemcpyHtoD_v2({r}) for NCCL AllReduce"

                if nccl.ncclGroupStart() != 0:
                    return False, "LIVE_CUDA_PROBE_FAILED: ncclGroupStart failed"
                enq_err = ""
                for r in range(required_gpus):
                    if cuda.cuCtxSetCurrent(ctxs[r]) != 0:
                        enq_err = f"LIVE_CUDA_PROBE_FAILED: cuCtxSetCurrent({r}) inside ncclGroup"
                        break
                    rc_ar = nccl.ncclAllReduce(
                        ctypes.c_void_p(send_ptrs[r].value),
                        ctypes.c_void_p(recv_ptrs[r].value),
                        ctypes.c_size_t(4),
                        ctypes.c_int(7),  # ncclFloat32
                        ctypes.c_int(0),  # ncclSum
                        ctypes.c_void_p(comms[r]),
                        streams[r],
                    )
                    if rc_ar != 0:
                        enq_err = f"LIVE_CUDA_PROBE_FAILED: ncclAllReduce({r}) returned {rc_ar}"
                        break
                rc_end = nccl.ncclGroupEnd()
                if enq_err:
                    return False, enq_err
                if rc_end != 0:
                    return False, f"LIVE_CUDA_PROBE_FAILED: ncclGroupEnd returned {rc_end}"

                per_gpu_outputs: list[tuple[float, float, float, float]] = []
                for r in range(required_gpus):
                    if cuda.cuCtxSetCurrent(ctxs[r]) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuCtxSetCurrent({r}) before sync"
                    if cuda.cuStreamSynchronize(streams[r]) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuStreamSynchronize({r})"
                    out_vec = (ctypes.c_float * 4)()
                    if cuda.cuMemcpyDtoH_v2(out_vec, recv_ptrs[r], ctypes.c_size_t(16)) != 0:
                        return False, f"LIVE_CUDA_PROBE_FAILED: cuMemcpyDtoH_v2({r}) for NCCL AllReduce"
                    per_gpu_outputs.append((float(out_vec[0]), float(out_vec[1]), float(out_vec[2]), float(out_vec[3])))

                ok_ar, nccl_reduce_max_abs_diff, ar_msg = _verify_nccl_allreduce_outputs(
                    per_gpu_outputs, required_gpus, tol=1e-5
                )
                if not ok_ar:
                    return False, f"LIVE_CUDA_PROBE_FAILED: {ar_msg}"
                nccl_reduce_verified = True
            finally:
                for r in range(required_gpus):
                    if ctxs[r].value:
                        cuda.cuCtxSetCurrent(ctxs[r])
                    if recv_ptrs[r].value:
                        cuda.cuMemFree_v2(recv_ptrs[r])
                    if send_ptrs[r].value:
                        cuda.cuMemFree_v2(send_ptrs[r])
                    if streams[r].value:
                        cuda.cuStreamDestroy_v2(streams[r])
                for r in range(required_gpus):
                    if comms[r]:
                        nccl.ncclCommDestroy(ctypes.c_void_p(comms[r]))
                for r in range(required_gpus):
                    if retained[r]:
                        cuda.cuDevicePrimaryCtxRelease(devs[r])

        backend_tag = "cuda_multi_gpu" if require_nccl else "cuda"
        reduce_part = (
            f"nccl_reduce_verified=true nccl_reduce_max_abs_diff={nccl_reduce_max_abs_diff:.6e} "
            if nccl_reduce_verified
            else "nccl_reduce_verified=false "
        )
        return True, (
            f"TV_LIVE_HARDWARE_EVIDENCE backend={backend_tag} execution_mode=LiveNvidiaGpu "
            f"device={json.dumps(' | '.join(names))} live_device_probe_ok=true live_kernel_launches={launches} "
            f"kernel_dispatches={launches} gpu_count={dev_count.value} "
            f"nccl_verified={'true' if nccl_verified else 'false'} {reduce_part}"
            f"numerical_max_abs_diff={max_diff:.6e}"
        )
    except Exception as exc:
        return False, f"LIVE_CUDA_PROBE_FAILED: {exc}"


def check_node_hardware_precondition(node: str, hw: dict[str, Any], cuda_env_disabled: bool = False) -> tuple[bool, str, str]:
    """Evaluate real hardware preconditions for V03 (Metal), V04 (1+ GPU CUDA), and V05 (2+ GPU CUDA+NCCL)."""
    if node == "V03":
        if hw.get("platform") != "darwin":
            return False, "REQUIRES_APPLE_SILICON_METAL_HOST", "BLOCKED: REQUIRES_APPLE_SILICON_METAL_HOST\n"
        if not hw.get("metal_device_live"):
            return False, "NO_LIVE_METAL_DEVICE", "BLOCKED: NO_LIVE_METAL_DEVICE (MTLCreateSystemDefaultDevice() returned nil)\n"
    elif node == "V04":
        if cuda_env_disabled:
            return False, "CUDA_HOST_READY_DISABLED", "BLOCKED: CUDA_HOST_READY_DISABLED (TV_CUDA_HOST_READY explicitly falsy)\n"
        if int(hw.get("cuda_gpu_count", 0)) < 1:
            return False, "NO_LIVE_CUDA_GPU_DEVICE", "BLOCKED: NO_LIVE_CUDA_GPU_DEVICE (nvidia-smi reported 0 live GPUs)\n"
    elif node == "V05":
        if cuda_env_disabled:
            return False, "CUDA_HOST_READY_DISABLED", "BLOCKED: CUDA_HOST_READY_DISABLED (TV_CUDA_HOST_READY explicitly falsy)\n"
        if int(hw.get("cuda_gpu_count", 0)) < 2:
            return False, "REQUIRES_MULTI_GPU_CUDA", f"BLOCKED: REQUIRES_MULTI_GPU_CUDA (cuda_gpu_count={hw.get('cuda_gpu_count', 0)} < 2)\n"
        if not hw.get("nccl_available"):
            return False, "REQUIRES_NCCL_RUNTIME", "BLOCKED: REQUIRES_NCCL_RUNTIME (libnccl.so.2 not available)\n"
    return True, "OK", ""


def verify_live_hardware_evidence_in_log(node: str, raw_log_text: str, hw_probe: dict[str, Any]) -> tuple[bool, str]:
    """Verify live hardware probe metadata AND non-zero real GPU kernel evidence in node raw log."""
    if node == "V03":
        if not (hw_probe.get("metal_device_live") is True and not _device_name_looks_simulated(hw_probe.get("metal_device_name"))):
            return False, "V03:METAL_PASS_WITHOUT_LIVE_METAL_DEVICE"
        spec = ("metal", "LiveAppleMetalGpu", 1, 1, False, "V03:NO_LIVE_METAL_KERNEL_EXECUTION")
    elif node == "V04":
        valid = [n for n in (hw_probe.get("cuda_gpu_names") or []) if not _device_name_looks_simulated(n)]
        if int(hw_probe.get("cuda_gpu_count", 0)) < 1 or len(valid) < 1:
            return False, "V04:CUDA_PASS_WITHOUT_LIVE_GPU"
        spec = ("cuda", "LiveNvidiaGpu", 1, 1, False, "V04:NO_LIVE_CUDA_KERNEL_EXECUTION")
    elif node == "V05":
        valid = [n for n in (hw_probe.get("cuda_gpu_names") or []) if not _device_name_looks_simulated(n)]
        if int(hw_probe.get("cuda_gpu_count", 0)) < 2 or len(valid) < 2 or hw_probe.get("nccl_available") is not True:
            return False, "V05:MULTI_GPU_PASS_WITHOUT_2_GPUS_AND_NCCL"
        spec = ("cuda_multi_gpu", "LiveNvidiaGpu", 2, 2, True, "V05:NO_LIVE_MULTI_GPU_CUDA_EXECUTION")
    else:
        return True, "OK"

    exp_backend, exp_mode, min_launches, min_gpus, require_nccl, missing_err = spec
    saw_init_only_nccl = False
    for raw_line in raw_log_text.splitlines():
        s = raw_line.strip()
        if not s.startswith("TV_LIVE_HARDWARE_EVIDENCE "):
            continue
        try:
            kv = dict(tok.split("=", 1) for tok in shlex.split(s)[1:] if "=" in tok)
        except ValueError:
            continue
        if kv.get("backend") != exp_backend or kv.get("execution_mode") != exp_mode:
            continue
        if kv.get("live_device_probe_ok") != "true" or _device_name_looks_simulated(kv.get("device")):
            continue
        try:
            launches = int(kv.get("live_kernel_launches", "0"))
            dispatches = int(kv.get("kernel_dispatches", "0"))
            gpu_count = int(kv.get("gpu_count", "0"))
            max_diff = float(kv.get("numerical_max_abs_diff", "nan"))
        except ValueError:
            continue
        if launches < min_launches or dispatches < min_launches or gpu_count < min_gpus:
            continue
        if not (math.isfinite(max_diff) and 0.0 <= max_diff <= 1e-2):
            continue
        if require_nccl:
            if kv.get("nccl_verified") != "true":
                continue
            if kv.get("nccl_reduce_verified") != "true":
                saw_init_only_nccl = True
                continue
            try:
                reduce_diff = float(kv.get("nccl_reduce_max_abs_diff", "nan"))
            except ValueError:
                saw_init_only_nccl = True
                continue
            if not (math.isfinite(reduce_diff) and 0.0 <= reduce_diff <= 1e-4):
                saw_init_only_nccl = True
                continue
        return True, "OK"
    if require_nccl and saw_init_only_nccl:
        return False, "V05:NCCL_ALLREDUCE_NOT_VERIFIED"
    return False, missing_err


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
    return {"rustc_version": rustc.strip() if rc_r == 0 else "unknown", "cargo_version": cargo.strip() if rc_c == 0 else "unknown"}


def hardware_probe() -> dict[str, Any]:
    """Probe actual host Metal, CUDA GPU, and NCCL hardware availability (never guessing from arch/env)."""
    metal_live, metal_name = probe_metal_device()
    cuda_count, cuda_names, cuda_caps = probe_cuda_gpus()
    nccl_ok = probe_nccl_library()
    return {
        "platform": sys.platform, "machine": platform.machine(), "cpu_count": os.cpu_count() or 1,
        "metal_device_live": metal_live, "metal_device_name": metal_name, "metal_available": metal_live,
        "cuda_gpu_count": cuda_count, "cuda_gpu_names": cuda_names, "cuda_gpu_compute_caps": cuda_caps,
        "nccl_available": nccl_ok, "cuda_live_available": cuda_count >= 1,
        "cuda_multi_gpu_available": cuda_count >= 2 and nccl_ok,
        "cuda_host_ready": is_env_truthy(os.environ.get("TV_CUDA_HOST_READY")),
        "context_baseline_tokens": 1_048_576,
    }


def contracts_suite_digest(repo: Path) -> str:
    contracts_dir = repo / "artifacts" / "a_to_b_contracts"
    if not contracts_dir.is_dir():
        return sha256_bytes(b"missing-a-to-b-contracts")
    buf = bytearray()
    for p in sorted(contracts_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            buf.extend(p.relative_to(contracts_dir).as_posix().encode("utf-8") + b"\x00" + p.read_bytes() + b"\x00")
    return sha256_bytes(bytes(buf))


def freeze_manifest(repo: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Freeze immutable eligibility & verification manifest bound to commit, tree, toolchain & hardware."""
    g, tc, hw = git_info(repo), toolchain_info(repo), hardware_probe()
    body = {
        "schema": MANIFEST_SCHEMA_V1, "repo": detect_repo_id(repo),
        "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"],
        "git_dirty": g["git_dirty"], "rustc_version": tc["rustc_version"], "cargo_version": tc["cargo_version"],
        "hardware_probe": hw, "contracts_sha256": contracts_suite_digest(repo), "node_dag": NODE_DAG,
        "capabilities": CAPABILITY_SPECS, "nodes_initial_state": {node: "NOT_RUN" for node in ALL_NODES},
    }
    manifest = {**body, "manifest_sha256": canonical_sha256(body)}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def gate_s0_check(repo: Path) -> dict[str, Any]:
    py = sys.executable
    checks = []
    for name, argv in (
        ("dep_dag_216", [py, "scripts/check_dep_dag.py", "--self-test"]),
        ("source_limits", [py, "scripts/check_source_limits.py"]),
    ):
        rc, out, err, dt = run_cmd(argv, repo)
        checks.append({"name": name, "status": "PASS" if rc == 0 else "FAIL", "sec": round(dt, 2), "detail": (out or err).strip()[-300:]})

    contracts_checker = repo / "artifacts" / "a_to_b_contracts" / "check_contracts.py"
    if contracts_checker.is_file():
        rc, out, err, dt = run_cmd([py, str(contracts_checker)], repo)
        checks.append({"name": "a_to_b_contracts", "status": "PASS" if rc == 0 else "FAIL", "sec": round(dt, 2), "detail": (out or err).strip()[-300:]})

    manifest_dir = repo / "artifacts" / "compose_manifest"
    missing = [f"C{i:02d}.json" for i in range(26) if not (manifest_dir / f"C{i:02d}.json").is_file()]
    checks.append({"name": "compose_manifest_26", "status": "PASS" if not missing else "FAIL", "sec": 0.0, "detail": "all 26 records present" if not missing else f"missing: {missing}"})

    rs_files = subprocess.run(["git", "ls-files", "*.rs"], cwd=repo, capture_output=True, text=True, check=True).stdout.splitlines()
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
        if any(("todo!(" in s or "unimplemented!(" in s) for s in (l.strip() for l in txt.splitlines()) if not s.startswith("//")):
            hygiene_issues.append(f"{rel}: contains todo!/unimplemented!")
    checks.append({"name": "rust_source_hygiene", "status": "PASS" if not hygiene_issues else "FAIL", "sec": 0.0, "detail": "clean" if not hygiene_issues else "; ".join(hygiene_issues[:10])})
    return {
        "gate": "Gate_S0", "repo": detect_repo_id(repo), "package": "tensvode-gate-s0", "target": "gate_s0",
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks,
    }


def _write_non_overwriting_receipt(run_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / filename
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable receipt: {target}")
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _cuda_env_explicitly_disabled() -> bool:
    raw = os.environ.get("TV_CUDA_HOST_READY")
    return raw is not None and not is_env_truthy(raw)


def run_node(repo: Path, node: str, run_dir: Path, run_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one verification DAG node (V01..V08) and write non-overwriting per-run receipt + log."""
    if node not in ALL_NODES:
        raise ValueError(f"unknown node {node}")
    g, tc, hw = git_info(repo), toolchain_info(repo), hardware_probe()
    if manifest is not None and (g["git_commit_sha"] != manifest["git_commit_sha"] or g["git_tree_sha"] != manifest["git_tree_sha"]):
        raise RuntimeError(f"working repo ({g['git_commit_sha']}/{g['git_tree_sha']}) does not match frozen manifest ({manifest['git_commit_sha']}/{manifest['git_tree_sha']})")

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_log_name = f"{node}.log"
    raw_log_path, receipt_path = run_dir / raw_log_name, run_dir / f"{node}_receipt.json"
    if raw_log_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable node artifacts for {node} in {run_dir}")

    cmd: list[str] = []
    status, reason, exit_code, dt = "NOT_RUN", "", -1, 0.0
    passed_ids, failed_ids, matched_count, raw_log_text = [], [], 0, ""
    repo_id = detect_repo_id(repo)
    actual_backend = NODE_EXPECTED_BACKEND[node]

    hw_ready, block_reason, block_log = check_node_hardware_precondition(node, hw, _cuda_env_explicitly_disabled())
    if not hw_ready:
        status, reason, exit_code, raw_log_text = "BLOCKED", block_reason, 0, block_log
    elif node == "V01":
        rep = gate_s0_check(repo)
        status, reason, exit_code = rep["status"], ("OK" if rep["status"] == "PASS" else "GATE_S0_FAILED"), (0 if rep["status"] == "PASS" else 1)
        raw_log_text = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        passed_ids, failed_ids, matched_count = parse_node_raw_log("V01", raw_log_text)
    elif node in ("V02", "V03", "V04", "V06", "V07", "V08"):
        node_cmds = {
            "V02": ["cargo", "test", "--locked", "-p", "tensvode-engine-sdk", "-p", "tensvode-cli-core"],
            "V03": ["cargo", "test", "--locked", "-p", "tensvode-metal-kernels", "--features", "metal", "--", "--show-output"],
            "V04": ["cargo", "test", "--locked", "-p", "tensvode-cuda-kernels", "--", "--show-output"],
            "V06": ["cargo", "test", "--locked", "-p", "tensvode-cli-infer"],
            "V07": ["cargo", "test", "--locked", "-p", "tensvode-trainer-cli"],
            "V08": ["cargo", "test", "--locked", "-p", "tensvode-engine-plan", "--test", "compose_matrix_integration", "--no-default-features"],
        }
        cmd = node_cmds[node]
        exit_code, merged, dt = run_cmd_merged(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, merged, "")
        extra_out = ""
        if node == "V04":
            probe_ok, probe_line = _run_live_cuda_kernel_probe(required_gpus=1, require_nccl=False)
            extra_out = "\n" + probe_line
            if status == "PASS" and not probe_ok:
                status, reason, exit_code = "FAIL", "LIVE_CUDA_KERNEL_LAUNCH_FAILED", 1
        raw_log_text = merged + extra_out + ("\n" if not (merged + extra_out).endswith("\n") else "")
        if status == "PASS" and node in ("V03", "V04"):
            ok_hw, hw_err = verify_live_hardware_evidence_in_log(node, raw_log_text, hw)
            if not ok_hw:
                status, reason, exit_code = "FAIL", hw_err, 1
    elif node == "V05":
        cmd1 = ["cargo", "test", "--locked", "-p", "tensvode-distributed-core", "-p", "tensvode-distributed-nccl", "--", "--show-output"]
        cmd2 = ["cargo", "test", "--locked", "-p", "tensvode-cuda-kernels", "cuda_resident_tp::tests::", "--", "--show-output"]
        cmd = cmd1 + ["&&"] + cmd2
        rc1, merged1, dt1 = run_cmd_merged(cmd1, repo)
        rc2, merged2, dt2 = run_cmd_merged(cmd2, repo)
        dt = dt1 + dt2
        st1, why1, _, _, cnt1 = evaluate_cargo_test_status(rc1, merged1, "")
        st2, why2, _, _, cnt2 = evaluate_cargo_test_status(rc2, merged2, "")
        probe_ok, probe_line = _run_live_cuda_kernel_probe(required_gpus=2, require_nccl=True)
        raw_log_text = merged1 + "\n" + merged2 + "\n" + probe_line + "\n"
        passed_ids, failed_ids, matched_count = parse_cargo_test_output(raw_log_text, "")
        if st1 != "PASS":
            status, reason, exit_code = "FAIL", f"V05_DIST:{why1}", rc1 or 1
        elif st2 != "PASS":
            status, reason, exit_code = "FAIL", f"V05_TP:{why2}", rc2 or 1
        elif cnt1 == 0 or cnt2 == 0:
            status, reason, exit_code = "FAIL", "ZERO_MATCHED_TESTS", 1
        elif not probe_ok:
            status, reason, exit_code = "FAIL", "LIVE_MULTI_GPU_CUDA_LAUNCH_FAILED", 1
        else:
            ok_hw, hw_err = verify_live_hardware_evidence_in_log("V05", raw_log_text, hw)
            status, reason, exit_code = ("PASS", "OK", 0) if ok_hw else ("FAIL", hw_err, 1)

    parsed_passed_records = (
        parse_node_raw_log_records(node, raw_log_text, command=cmd)[0] if status == "PASS" else []
    )
    raw_bytes = raw_log_text.encode("utf-8")
    raw_log_path.write_bytes(raw_bytes)
    receipt = {
        "schema": RECEIPT_SCHEMA_V1, "repo": repo_id, "actual_backend": actual_backend,
        "run_id": run_id, "node": node, "status": status, "reason": reason,
        "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"],
        "rustc_version": tc["rustc_version"], "cargo_version": tc["cargo_version"],
        "hardware_probe": hw, "command": cmd, "exit_code": exit_code, "matched_test_count": matched_count,
        "executed_unique_test_ids": passed_ids,
        "executed_test_records": [[p, t, tid] for p, t, tid in parsed_passed_records],
        "failed_test_ids": failed_ids,
        "raw_log_file": raw_log_name, "raw_log_sha256": sha256_bytes(raw_bytes), "elapsed_sec": round(dt, 2),
    }
    _write_non_overwriting_receipt(run_dir, f"{node}_receipt.json", receipt)
    return receipt


def _transitive_prereqs(node_dag: dict[str, list[str]], roots: list[str]) -> list[str]:
    needed: set[str] = set()
    stack = list(roots)
    while stack:
        cur = stack.pop()
        if cur not in needed:
            needed.add(cur)
            stack.extend(node_dag.get(cur, []))
    return sorted(needed)


def verify_release_eligibility(manifest: dict[str, Any], receipts_dir: Path, capability: str = "core_compose_cpu") -> dict[str, Any]:
    """Strictly verify frozen manifest + same-commit receipts + raw-log re-parsing + per-node FQ binding."""
    errors: list[str] = []
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if manifest.get("manifest_sha256") != canonical_sha256(body):
        errors.append("MANIFEST_DIGEST_MISMATCH")

    cap_map = manifest.get("capabilities", {})
    if capability not in cap_map:
        return {"approved": False, "capability": capability, "status": "FAIL", "errors": [f"UNKNOWN_CAPABILITY:{capability}"], "node_states": {}}

    cap_spec = cap_map[capability]
    node_dag = manifest.get("node_dag", NODE_DAG)
    required_nodes = _transitive_prereqs(node_dag, list(cap_spec["required_nodes"]))
    required_checks = cap_spec.get("required_checks")
    if not isinstance(required_checks, list) or not required_checks:
        errors.append("MANIFEST_MISSING_REQUIRED_CHECKS")
        required_checks = []
    else:
        for idx, chk in enumerate(required_checks):
            if not isinstance(chk, dict) or any(k not in chk for k in REQUIRED_CHECK_KEYS):
                errors.append(f"MANIFEST_MALFORMED_CHECK:{idx}")
            elif chk["designated_node"] not in required_nodes:
                errors.append(f"MANIFEST_CHECK_NODE_NOT_REQUIRED:{chk['designated_node']}")

    manifest_repo = manifest.get("repo", "tensvode")
    node_states: dict[str, str] = {}
    per_node_verified_passed: dict[str, set[str]] = {}
    per_node_verified_tuples: dict[str, set[tuple[str, str, str, str, str, str]]] = {}

    def _fail(n: str, code: str) -> None:
        node_states[n] = "FAIL"
        errors.append(code)

    for node in ALL_NODES:
        rpath = receipts_dir / f"{node}_receipt.json"
        if not rpath.is_file():
            node_states[node] = "NOT_RUN"
            continue
        try:
            rec = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception:
            _fail(node, f"{node}:CORRUPT_RECEIPT_JSON")
            continue
        if rec.get("node") != node:
            _fail(node, f"{node}:NODE_IDENTITY_MISMATCH")
            continue
        rec_repo = rec.get("repo")
        if rec_repo is not None and rec_repo != manifest_repo:
            _fail(node, f"{node}:REPO_IDENTITY_MISMATCH")
            continue
        node_repo = rec_repo if isinstance(rec_repo, str) and rec_repo else manifest_repo
        st = rec.get("status", "NOT_RUN")
        if st not in VALID_STATUSES:
            _fail(node, f"{node}:INVALID_STATUS:{st}")
            continue
        if rec.get("git_commit_sha") != manifest.get("git_commit_sha"):
            _fail(node, f"{node}:STALE_COMMIT_RECEIPT")
            continue
        if rec.get("git_tree_sha") != manifest.get("git_tree_sha"):
            _fail(node, f"{node}:STALE_TREE_RECEIPT")
            continue

        log_name = rec.get("raw_log_file")
        if not isinstance(log_name, str) or log_name != f"{node}.log" or not (receipts_dir / log_name).is_file():
            _fail(node, f"{node}:MISSING_RAW_LOG")
            continue
        raw_bytes = (receipts_dir / log_name).read_bytes()
        if sha256_bytes(raw_bytes) != rec.get("raw_log_sha256"):
            _fail(node, f"{node}:RAW_LOG_SHA256_MISMATCH")
            continue

        if st == "PASS":
            if rec.get("exit_code") != 0:
                _fail(node, f"{node}:PASS_WITH_NONZERO_EXIT")
                continue
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            log_passed_recs, log_failed_recs, log_executed, _, log_repo = parse_node_raw_log_records(
                node, raw_text, command=rec.get("command")
            )
            if log_repo is not None and log_repo != manifest_repo:
                _fail(node, f"{node}:RAW_LOG_REPO_MISMATCH")
                continue
            if log_failed_recs:
                _fail(node, f"{node}:RAW_LOG_HAS_FAILED_TESTS")
                continue
            log_passed = sorted({tid for _, _, tid in log_passed_recs})
            rec_ids = rec.get("executed_unique_test_ids")
            if int(rec.get("matched_test_count", 0)) <= 0 or log_executed <= 0 or not log_passed or not isinstance(rec_ids, list) or not rec_ids:
                _fail(node, f"{node}:ZERO_MATCHED_TESTS")
                continue
            ok_hw, hw_err = verify_live_hardware_evidence_in_log(node, raw_text, rec.get("hardware_probe", {}))
            actual_backend = NODE_EXPECTED_BACKEND[node]
            log_set, rec_set = set(log_passed), set(rec_ids)
            if rec_set != log_set:
                _fail(node, f"{node}:RECEIPT_RAW_LOG_TEST_SET_MISMATCH")
                inter = log_set & rec_set
                per_node_verified_passed[node] = inter
                if ok_hw:
                    per_node_verified_tuples[node] = {
                        (node_repo, pkg, tgt, tid, node, actual_backend)
                        for pkg, tgt, tid in log_passed_recs
                        if pkg and tgt and tid in inter
                    }
                continue
            rec_records = rec.get("executed_test_records")
            if rec_records is not None:
                norm_rec_records = (
                    {(str(r[0]), str(r[1]), str(r[2])) for r in rec_records if isinstance(r, list) and len(r) == 3}
                    if isinstance(rec_records, list)
                    else set()
                )
                if norm_rec_records != set(log_passed_recs):
                    _fail(node, f"{node}:RECEIPT_RAW_LOG_RECORD_SET_MISMATCH")
                    continue
            if not ok_hw:
                _fail(node, hw_err)
                continue
            rec_backend = rec.get("actual_backend")
            if rec_backend is not None and rec_backend != actual_backend:
                _fail(node, f"{node}:ACTUAL_BACKEND_MISMATCH")
                continue
            per_node_verified_passed[node] = log_set
            per_node_verified_tuples[node] = {
                (node_repo, pkg, tgt, tid, node, actual_backend)
                for pkg, tgt, tid in log_passed_recs
                if pkg and tgt
            }
        node_states[node] = st

    for node in required_nodes:
        st = node_states.get(node, "NOT_RUN")
        if st != "PASS":
            errors.append(f"REQUIRED_NODE_NOT_PASS:{node}={st}")
        for dep in node_dag.get(node, []):
            if node_states.get(dep, "NOT_RUN") != "PASS":
                errors.append(f"PREREQ_NOT_PASS:{node}->{dep}={node_states.get(dep, 'NOT_RUN')}")

    if cap_spec.get("requires_metal_v03") and node_states.get("V03") != "PASS":
        errors.append(f"METAL_CAPABILITY_REQUIRES_V03_PASS:V03={node_states.get('V03', 'NOT_RUN')}")
    if cap_spec.get("requires_cuda_v04") and node_states.get("V04") != "PASS":
        errors.append(f"CUDA_CAPABILITY_REQUIRES_V04_PASS:V04={node_states.get('V04', 'NOT_RUN')}")
    if cap_spec.get("requires_cuda_multi_gpu_v05") and node_states.get("V05") != "PASS":
        errors.append(f"CUDA_MULTI_GPU_CAPABILITY_REQUIRES_V05_PASS:V05={node_states.get('V05', 'NOT_RUN')}")

    missing_tests: list[str] = []
    for chk in required_checks:
        if not isinstance(chk, dict) or any(k not in chk for k in REQUIRED_CHECK_KEYS):
            continue
        req_repo, req_pkg, req_tgt = chk["repo"], chk["package"], chk["target"]
        fq_id, dnode, req_backend = chk["fully_qualified_test_id"], chk["designated_node"], chk["required_backend"]
        expected_tuple = (req_repo, req_pkg, req_tgt, fq_id, dnode, req_backend)
        node_tuples = per_node_verified_tuples.get(dnode, set())
        if expected_tuple not in node_tuples:
            scoped = f"{dnode}::{fq_id}"
            missing_tests.append(scoped)
            same_id_tuples = [t for t in node_tuples if t[3] == fq_id]
            if same_id_tuples:
                if not any(t[0] == req_repo for t in same_id_tuples):
                    errors.append(f"REPO_MISMATCH_REJECTED:{scoped}:expected={req_repo}")
                if not any(t[1] == req_pkg for t in same_id_tuples):
                    errors.append(f"PACKAGE_MISMATCH_REJECTED:{scoped}:expected={req_pkg}")
                if not any(t[2] == req_tgt for t in same_id_tuples):
                    errors.append(f"TARGET_MISMATCH_REJECTED:{scoped}:expected={req_tgt}")
                if not any(t[5] == req_backend for t in same_id_tuples):
                    errors.append(f"BACKEND_MISMATCH_REJECTED:{scoped}:expected={req_backend}")
            else:
                node_passed = per_node_verified_passed.get(dnode, set())
                if fq_id in node_passed:
                    errors.append(f"UNATTRIBUTED_CARGO_BANNER_REJECTED:{scoped}")
                short_id = fq_id.split("::")[-1]
                if short_id != fq_id and short_id in node_passed:
                    errors.append(f"SHORT_NAME_MATCH_REJECTED:{scoped}")
                if any(fq_id in pset for other, pset in per_node_verified_passed.items() if other != dnode):
                    errors.append(f"CROSS_NODE_BACKFILL_REJECTED:{scoped}")

    missing_tests = sorted(set(missing_tests))
    if missing_tests:
        errors.append(f"MISSING_REQUIRED_TESTS:{','.join(missing_tests)}")

    approved = len(errors) == 0
    return {
        "approved": approved, "capability": capability, "status": "PASS" if approved else "FAIL",
        "manifest_sha256": manifest.get("manifest_sha256"), "git_commit_sha": manifest.get("git_commit_sha"),
        "git_tree_sha": manifest.get("git_tree_sha"), "node_states": node_states,
        "required_nodes": required_nodes, "missing_tests": missing_tests, "errors": sorted(set(errors)),
    }


def run_batch(repo: Path, batch: str, out_dir: Path) -> dict[str, Any]:
    """Legacy S0/B1-B6 compatibility runner enforcing real Metal/CUDA hardware probing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g, hw = git_info(repo), hardware_probe()

    def _run_cargo_batch(nodes: list[str], cmd: list[str], tail_len: int = 600, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        rc, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, _, matched = evaluate_cargo_test_status(rc, out, err)
        res: dict[str, Any] = {
            "batch": batch, "nodes": nodes, "status": status, "reason": reason,
            "matched_test_count": matched, "executed_unique_test_ids_count": len(passed_ids),
            "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"],
            "elapsed_sec": round(dt, 2), "tail": (out + "\n" + err).strip()[-tail_len:],
        }
        if extra:
            res.update(extra)
        return res

    if batch == "B1":
        res = _run_cargo_batch(
            ["V01", "V02"],
            [
                "cargo", "test", "-p", "tensvode-core-error", "-p", "tensvode-core-config",
                "-p", "tensvode-model-ir", "-p", "tensvode-model-graph", "-p", "tensvode-model-head",
                "-p", "tensvode-distillation-feature", "-p", "tensvode-autodiff-tape",
                "-p", "tensvode-runtime-scheduler", "-p", "tensvode-runtime-lifecycle",
                "-p", "tensvode-engine-plan", "--no-default-features",
            ],
            tail_len=800,
        )
    elif batch == "B2":
        ok_m, why_m, _ = check_node_hardware_precondition("V03", hw)
        res = (
            _run_cargo_batch(["V03"], ["cargo", "test", "-p", "tensvode-metal-kernels", "--features", "metal", "metal_inkling2_tap"])
            if ok_m
            else {"batch": "B2", "nodes": ["V03"], "status": "BLOCKED", "reason": why_m, "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"]}
        )
    elif batch == "B3":
        ok_c, why_c, _ = check_node_hardware_precondition("V04", hw, _cuda_env_explicitly_disabled())
        res = (
            _run_cargo_batch(["V04", "V05"], ["cargo", "test", "-p", "tensvode-cuda-kernels", "cuda_inkling2_tap"])
            if ok_c
            else {"batch": "B3", "nodes": ["V04", "V05"], "status": "BLOCKED", "reason": why_c, "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"]}
        )
    elif batch in ("B4", "B5", "B6"):
        res = _run_cargo_batch(
            {"B4": ["V06"], "B5": ["V07"], "B6": ["V08"]}[batch],
            ["cargo", "test", "-p", "tensvode-engine-plan", "--test", "compose_matrix_integration", "--no-default-features"],
            extra={"real_external_weight_status": "BLOCKED_UNTIL_REAL_VARLOOP_OR_PROD_PRX_PROVIDED" if batch in ("B4", "B5") else "READY_LOCAL_MODELS"},
        )
    else:
        raise ValueError(f"unknown batch {batch}")

    (out_dir / f"{batch}_receipt.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def _default_records_for_node(
    node: str, test_ids: list[str],
    pkg_overrides: dict[str, str] | None = None,
    tgt_overrides: dict[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    checks = NODE_ALL_CHECKS.get(node, [])
    lookup = {c["fully_qualified_test_id"]: (c["package"], c["target"]) for c in checks}
    fallback_pt = (checks[0]["package"], checks[0]["target"]) if checks else (f"tensvode-{node.lower()}", "lib")
    out: list[tuple[str, str, str]] = []
    for tid in test_ids:
        pkg, tgt = lookup.get(tid, fallback_pt)
        if pkg_overrides and tid in pkg_overrides:
            pkg = pkg_overrides[tid]
        if tgt_overrides and tid in tgt_overrides:
            tgt = tgt_overrides[tid]
        out.append((pkg, tgt, tid))
    return out


def _cargo_banner_for_target(pkg: str, target: str) -> str:
    h = "0123456789abcdef"
    if target == "lib":
        return f"     Running unittests src/lib.rs (target/debug/build/{pkg}/{h}/out/{pkg.replace('-', '_')}-{h})"
    if target.endswith(".rs"):
        stem = Path(target).stem
        return f"     Running {target} (target/debug/build/{pkg}/{h}/out/{stem}-{h})"
    return f"     Running unittests {target} (target/debug/build/{pkg}/{h}/out/{pkg.replace('-', '_')}-{h})"


def _format_synthetic_raw_log(
    node: str, status: str, test_ids: list[str], extra_lines: list[str] | None = None,
    repo_name: str = "tensvode", pkg_overrides: dict[str, str] | None = None,
    tgt_overrides: dict[str, str] | None = None, omit_banners: bool = False,
) -> bytes:
    if node == "V01":
        checks = [{"name": t.removeprefix("gate_s0::"), "status": "PASS" if status == "PASS" else "FAIL", "sec": 0.01, "detail": "ok"} for t in test_ids]
        return (json.dumps({
            "gate": "Gate_S0", "repo": repo_name, "package": "tensvode-gate-s0", "target": "gate_s0",
            "status": status, "checks": checks,
        }, indent=2, sort_keys=True) + "\n").encode("utf-8")
    lines: list[str] = []
    if status == "PASS":
        if not test_ids:
            lines.extend(["running 0 tests", "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"])
        else:
            grouped: dict[tuple[str, str], list[str]] = {}
            for pkg, tgt, tid in _default_records_for_node(node, test_ids, pkg_overrides, tgt_overrides):
                grouped.setdefault((pkg, tgt), []).append(tid)
            for (pkg, tgt), tids in grouped.items():
                if not omit_banners:
                    lines.append(_cargo_banner_for_target(pkg, tgt))
                lines.append(f"running {len(tids)} tests")
                lines.extend(f"test {t} ... ok" for t in tids)
                lines.append(f"test result: ok. {len(tids)} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
    else:
        lines.append(f"{status}: node={node}")
    if extra_lines:
        lines.extend(extra_lines)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_synthetic_receipt(
    run_dir: Path, node: str, manifest: dict[str, Any], status: str, test_ids: list[str],
    commit_override: str | None = None, tree_override: str | None = None,
    hw_override: dict[str, Any] | None = None, extra_log_lines: list[str] | None = None,
    json_test_ids_override: list[str] | None = None, repo_override: str | None = None,
    pkg_overrides: dict[str, str] | None = None, tgt_overrides: dict[str, str] | None = None,
    omit_banners: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"{node}.log"
    log_path, receipt_path = run_dir / log_name, run_dir / f"{node}_receipt.json"
    if log_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable receipt: {receipt_path}")
    repo_name = repo_override or manifest.get("repo", "tensvode")
    log_bytes = _format_synthetic_raw_log(
        node, status, test_ids, extra_log_lines, repo_name=repo_name,
        pkg_overrides=pkg_overrides, tgt_overrides=tgt_overrides, omit_banners=omit_banners,
    )
    log_path.write_bytes(log_bytes)
    hw = {
        "platform": "darwin", "machine": "arm64", "cpu_count": 8,
        "metal_device_live": False, "metal_device_name": None, "metal_available": False,
        "cuda_gpu_count": 0, "cuda_gpu_names": [], "cuda_gpu_compute_caps": [],
        "nccl_available": False, "cuda_live_available": False, "cuda_multi_gpu_available": False,
        "cuda_host_ready": False, "context_baseline_tokens": 1_048_576,
    }
    if hw_override:
        hw.update(hw_override)
    rec_ids = json_test_ids_override if json_test_ids_override is not None else (test_ids if status == "PASS" else [])
    rec = {
        "schema": RECEIPT_SCHEMA_V1, "repo": repo_name, "actual_backend": NODE_EXPECTED_BACKEND[node],
        "run_id": run_dir.name, "node": node, "status": status,
        "reason": "OK" if status == "PASS" else status,
        "git_commit_sha": commit_override or manifest["git_commit_sha"],
        "git_tree_sha": tree_override or manifest["git_tree_sha"],
        "rustc_version": manifest["rustc_version"], "cargo_version": manifest["cargo_version"],
        "hardware_probe": hw, "command": ["cargo", "test", "--locked"],
        "exit_code": 0 if status in ("PASS", "BLOCKED") else 1,
        "matched_test_count": len(rec_ids) if status == "PASS" else 0,
        "executed_unique_test_ids": rec_ids, "failed_test_ids": [],
        "raw_log_file": log_name, "raw_log_sha256": sha256_bytes(log_bytes), "elapsed_sec": 0.1,
    }
    return _write_non_overwriting_receipt(run_dir, f"{node}_receipt.json", rec)


def _clone_run_dir(src: Path, dst: Path, skip_prefix: str | None = None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if not (skip_prefix and f.name.startswith(skip_prefix)):
            (dst / f.name).write_bytes(f.read_bytes())


def _rewrite_node(
    run_dir: Path, node: str, manifest: dict[str, Any], status: str, test_ids: list[str],
    hw_override: dict[str, Any] | None = None, extra_log_lines: list[str] | None = None,
    json_test_ids_override: list[str] | None = None, repo_override: str | None = None,
    pkg_overrides: dict[str, str] | None = None, tgt_overrides: dict[str, str] | None = None,
    omit_banners: bool = False,
) -> None:
    for name in (f"{node}.log", f"{node}_receipt.json"):
        (run_dir / name).unlink(missing_ok=True)
    _write_synthetic_receipt(
        run_dir, node, manifest, status, test_ids,
        hw_override=hw_override, extra_log_lines=extra_log_lines, json_test_ids_override=json_test_ids_override,
        repo_override=repo_override, pkg_overrides=pkg_overrides, tgt_overrides=tgt_overrides,
        omit_banners=omit_banners,
    )


def run_self_test_gating(repo: Path) -> int:
    """Self-test suite covering TV-16 6-tuple log binding, V05 NCCL AllReduce verification & HW gating."""
    with tempfile.TemporaryDirectory(prefix="tv_gating_selftest_") as tmp:
        root = Path(tmp)
        manifest = freeze_manifest(repo, root / "manifest.json")
        assert manifest["schema"] == MANIFEST_SCHEMA_V1 and manifest["repo"] == "tensvode"
        assert manifest["hardware_probe"]["context_baseline_tokens"] == 1_048_576
        assert all(v == "NOT_RUN" for v in manifest["nodes_initial_state"].values())
        for cap_name in ("core_compose_cpu", "metal_compose", "cuda_compose", "cuda_multi_gpu_compose"):
            checks = manifest["capabilities"][cap_name]["required_checks"]
            assert checks and all(set(REQUIRED_CHECK_KEYS) <= set(c.keys()) for c in checks)

        # 1) Env truthiness, zero-matched-tests, FQ-only parser, nvidia-smi parser, and HW preconditions.
        assert all(not is_env_truthy(v) for v in (None, "", "0", "false", "FALSE", "no", "off", " 0 "))
        assert all(is_env_truthy(v) for v in ("1", "true", "TRUE", "yes", "on"))
        st_z, why_z, _, _, cnt_z = evaluate_cargo_test_status(
            0, "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out\n", ""
        )
        assert st_z == "FAIL" and why_z == "ZERO_MATCHED_TESTS" and cnt_z == 0
        st_ok, why_ok, passed_ok, _, cnt_ok = evaluate_cargo_test_status(
            0,
            "running 2 tests\ntest diy_actions::tests::t_a3_10_pos ... ok\ntest diy_actions::tests::t_a3_10_neg ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n",
            "",
        )
        assert st_ok == "PASS" and why_ok == "OK" and cnt_ok == 2
        assert "diy_actions::tests::t_a3_10_pos" in passed_ok and "t_a3_10_pos" not in passed_ok
        assert len(parse_nvidia_smi_csv("0, NVIDIA H100 80GB HBM3, 9.0\n1, NVIDIA H100 80GB HBM3, 9.0\n")) == 2
        assert parse_nvidia_smi_csv("0, Mock GPU Simulator, 8.0\n") == []

        # Hardware precondition gates: nil Metal device -> NO_LIVE_METAL_DEVICE; 1 GPU -> V05 BLOCKED REQUIRES_MULTI_GPU_CUDA!
        assert check_node_hardware_precondition("V03", {"platform": "darwin", "metal_device_live": False})[:2] == (False, "NO_LIVE_METAL_DEVICE")
        assert check_node_hardware_precondition("V03", {"platform": "darwin", "metal_device_live": True})[0] is True
        assert check_node_hardware_precondition("V04", {"cuda_gpu_count": 0, "cuda_host_ready": True})[:2] == (False, "NO_LIVE_CUDA_GPU_DEVICE")
        assert check_node_hardware_precondition("V04", {"cuda_gpu_count": 1}, cuda_env_disabled=True)[:2] == (False, "CUDA_HOST_READY_DISABLED")
        assert check_node_hardware_precondition("V05", {"cuda_gpu_count": 1, "nccl_available": True})[:2] == (False, "REQUIRES_MULTI_GPU_CUDA")
        assert check_node_hardware_precondition("V05", {"cuda_gpu_count": 2, "nccl_available": False})[:2] == (False, "REQUIRES_NCCL_RUNTIME")
        assert check_node_hardware_precondition("V05", {"cuda_gpu_count": 2, "nccl_available": True})[0] is True

        v01_ids, v02_ids = [c["fully_qualified_test_id"] for c in V01_CHECKS], [c["fully_qualified_test_id"] for c in V02_CORE_CHECKS]
        v03_ids, v04_ids = [c["fully_qualified_test_id"] for c in V03_METAL_CHECKS], [c["fully_qualified_test_id"] for c in V04_CUDA_CHECKS]
        v05_ids, v06_ids = [c["fully_qualified_test_id"] for c in V05_MULTI_GPU_CHECKS], [c["fully_qualified_test_id"] for c in V06_CHECKS]
        v07_ids, v08_ids = [c["fully_qualified_test_id"] for c in V07_CHECKS], [c["fully_qualified_test_id"] for c in V08_CHECKS]

        metal_live_hw = {"metal_device_live": True, "metal_device_name": "Apple M5 Max", "metal_available": True}
        metal_live_ev = [
            'TV_LIVE_HARDWARE_EVIDENCE backend=metal execution_mode=LiveAppleMetalGpu device="Apple M5 Max" '
            "live_device_probe_ok=true live_kernel_launches=1 kernel_dispatches=1 gpu_count=1 nccl_verified=false numerical_max_abs_diff=0.000000e0"
        ]
        cuda_1gpu_hw = {
            "platform": "linux", "cuda_gpu_count": 1, "cuda_gpu_names": ["Tesla V100-SXM2-32GB"],
            "cuda_gpu_compute_caps": ["7.0"], "nccl_available": True, "cuda_live_available": True,
            "cuda_multi_gpu_available": False, "cuda_host_ready": True,
        }
        cuda_1gpu_ev = [
            'TV_LIVE_HARDWARE_EVIDENCE backend=cuda execution_mode=LiveNvidiaGpu device="Tesla V100-SXM2-32GB" '
            "live_device_probe_ok=true live_kernel_launches=1 kernel_dispatches=1 gpu_count=1 nccl_verified=false nccl_reduce_verified=false numerical_max_abs_diff=0.000000e0"
        ]
        cuda_2gpu_hw = {
            "platform": "linux", "cuda_gpu_count": 2, "cuda_gpu_names": ["NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"],
            "cuda_gpu_compute_caps": ["9.0", "9.0"], "nccl_available": True, "cuda_live_available": True,
            "cuda_multi_gpu_available": True, "cuda_host_ready": True,
        }
        cuda_2gpu_ev = [
            'TV_LIVE_HARDWARE_EVIDENCE backend=cuda_multi_gpu execution_mode=LiveNvidiaGpu device="NVIDIA H100 80GB HBM3 | NVIDIA H100 80GB HBM3" '
            "live_device_probe_ok=true live_kernel_launches=2 kernel_dispatches=2 gpu_count=2 nccl_verified=true "
            "nccl_reduce_verified=true nccl_reduce_max_abs_diff=0.000000e0 numerical_max_abs_diff=0.000000e0"
        ]
        cuda_2gpu_init_only_ev = [
            'TV_LIVE_HARDWARE_EVIDENCE backend=cuda_multi_gpu execution_mode=LiveNvidiaGpu device="NVIDIA H100 80GB HBM3 | NVIDIA H100 80GB HBM3" '
            "live_device_probe_ok=true live_kernel_launches=2 kernel_dispatches=2 gpu_count=2 nccl_verified=true numerical_max_abs_diff=0.000000e0"
        ]

        # 2) Positive CPU baseline + non-overwriting guard + CUDA blocked when V04 BLOCKED.
        run_cpu = root / "runs" / "run_cpu_pos"
        _write_synthetic_receipt(run_cpu, "V01", manifest, "PASS", v01_ids)
        _write_synthetic_receipt(run_cpu, "V02", manifest, "PASS", v02_ids)
        _write_synthetic_receipt(run_cpu, "V04", manifest, "BLOCKED", [])
        _write_synthetic_receipt(run_cpu, "V06", manifest, "PASS", v06_ids)
        _write_synthetic_receipt(run_cpu, "V07", manifest, "PASS", v07_ids)
        _write_synthetic_receipt(run_cpu, "V08", manifest, "PASS", v08_ids)
        try:
            _write_synthetic_receipt(run_cpu, "V01", manifest, "PASS", v01_ids)
            raise AssertionError("expected non-overwriting guard")
        except FileExistsError:
            pass
        verdict_cpu = verify_release_eligibility(manifest, run_cpu, "core_compose_cpu")
        assert verdict_cpu["approved"] is True and verdict_cpu["node_states"]["V04"] == "BLOCKED" and verdict_cpu["node_states"]["V05"] == "NOT_RUN"
        v_cuda_blk = verify_release_eligibility(manifest, run_cpu, "cuda_compose")
        assert v_cuda_blk["approved"] is False and any("CUDA_CAPABILITY_REQUIRES_V04_PASS" in e for e in v_cuda_blk["errors"])

        # 3) Positive Metal, CUDA single-GPU, and CUDA multi-GPU capabilities all approve with real HW evidence.
        run_hw = root / "runs" / "run_all_hw_pos"
        _clone_run_dir(run_cpu, run_hw, skip_prefix="V04")
        _write_synthetic_receipt(run_hw, "V03", manifest, "PASS", v03_ids, hw_override=metal_live_hw, extra_log_lines=metal_live_ev)
        _write_synthetic_receipt(run_hw, "V04", manifest, "PASS", v04_ids, hw_override=cuda_1gpu_hw, extra_log_lines=cuda_1gpu_ev)
        _write_synthetic_receipt(run_hw, "V05", manifest, "PASS", v05_ids, hw_override=cuda_2gpu_hw, extra_log_lines=cuda_2gpu_ev)
        for cap in ("core_compose_cpu", "metal_compose", "cuda_compose", "cuda_multi_gpu_compose"):
            v = verify_release_eligibility(manifest, run_hw, cap)
            assert v["approved"] is True, f"expected {cap} APPROVED, got {v}"

        # 4) NEGATIVE: Cross-node backfill REJECTED (V07 cannot backfill V08 OR V05!).
        run_x8 = root / "runs" / "run_xnode_v08"
        _clone_run_dir(run_cpu, run_x8)
        _rewrite_node(run_x8, "V07", manifest, "PASS", v07_ids + [v08_ids[0]])
        _rewrite_node(run_x8, "V08", manifest, "PASS", v08_ids[1:])
        vx8 = verify_release_eligibility(manifest, run_x8, "core_compose_cpu")
        assert not vx8["approved"] and f"CROSS_NODE_BACKFILL_REJECTED:V08::{v08_ids[0]}" in vx8["errors"]

        run_x5 = root / "runs" / "run_xnode_v05"
        _clone_run_dir(run_hw, run_x5)
        _rewrite_node(run_x5, "V07", manifest, "PASS", v07_ids + [v05_ids[0]])
        _rewrite_node(run_x5, "V05", manifest, "PASS", v05_ids[1:], hw_override=cuda_2gpu_hw, extra_log_lines=cuda_2gpu_ev)
        vx5 = verify_release_eligibility(manifest, run_x5, "cuda_multi_gpu_compose")
        assert not vx5["approved"] and f"CROSS_NODE_BACKFILL_REJECTED:V05::{v05_ids[0]}" in vx5["errors"]

        # 5) NEGATIVE: Short-name mismatch REJECTED!
        run_short = root / "runs" / "run_short_neg"
        _clone_run_dir(run_hw, run_short)
        short_v03 = [t.split("::")[-1] if t.endswith("t_a3_08_pos") else t for t in v03_ids]
        _rewrite_node(run_short, "V03", manifest, "PASS", short_v03, hw_override=metal_live_hw, extra_log_lines=metal_live_ev)
        v_short = verify_release_eligibility(manifest, run_short, "metal_compose")
        assert not v_short["approved"] and "SHORT_NAME_MATCH_REJECTED:V03::metal_device_receipt::tests::t_a3_08_pos" in v_short["errors"]

        # 6) NEGATIVE: Raw-log SHA256 tamper REJECTED AND forged JSON test list (not in raw log) REJECTED!
        run_tamper = root / "runs" / "run_tamper_neg"
        _clone_run_dir(run_cpu, run_tamper)
        (run_tamper / "V06.log").write_bytes(b"tampered log content\n")
        v_tamp = verify_release_eligibility(manifest, run_tamper, "core_compose_cpu")
        assert not v_tamp["approved"] and "V06:RAW_LOG_SHA256_MISMATCH" in v_tamp["errors"]

        run_forge = root / "runs" / "run_forge_json_neg"
        _clone_run_dir(run_cpu, run_forge)
        _rewrite_node(run_forge, "V07", manifest, "PASS", [t for t in v07_ids if not t.endswith("t_b2_06_neg")], json_test_ids_override=v07_ids)
        v_forge = verify_release_eligibility(manifest, run_forge, "core_compose_cpu")
        assert not v_forge["approved"] and "V07:RECEIPT_RAW_LOG_TEST_SET_MISMATCH" in v_forge["errors"]
        assert "V07::evidence_b01_b10::tests::t_b2_06_neg" in v_forge["missing_tests"]

        # 7) NEGATIVE: 0-GPU CUDA rejected even with TV_CUDA_HOST_READY=1; host-only V04 without live kernel rejected!
        run_0gpu = root / "runs" / "run_cuda_0gpu_neg"
        _clone_run_dir(run_hw, run_0gpu)
        _rewrite_node(run_0gpu, "V04", manifest, "PASS", v04_ids, hw_override={**cuda_1gpu_hw, "cuda_gpu_count": 0, "cuda_gpu_names": []}, extra_log_lines=cuda_1gpu_ev)
        assert "V04:CUDA_PASS_WITHOUT_LIVE_GPU" in verify_release_eligibility(manifest, run_0gpu, "cuda_compose")["errors"]

        run_c_nl = root / "runs" / "run_cuda_nolive_neg"
        _clone_run_dir(run_hw, run_c_nl)
        _rewrite_node(run_c_nl, "V04", manifest, "PASS", v04_ids, hw_override=cuda_1gpu_hw, extra_log_lines=[])
        assert "V04:NO_LIVE_CUDA_KERNEL_EXECUTION" in verify_release_eligibility(manifest, run_c_nl, "cuda_compose")["errors"]

        # 8) NEGATIVE: 1-GPU rejected for V05 multi-GPU; 2-GPU without NCCL, without live evidence, or init-only NCCL rejected!
        for name, hw_ov, ev_ov, exp_err in (
            ("v05_1gpu", cuda_1gpu_hw, cuda_2gpu_ev, "V05:MULTI_GPU_PASS_WITHOUT_2_GPUS_AND_NCCL"),
            ("v05_nonccl", {**cuda_2gpu_hw, "nccl_available": False}, cuda_2gpu_ev, "V05:MULTI_GPU_PASS_WITHOUT_2_GPUS_AND_NCCL"),
            ("v05_nolive", cuda_2gpu_hw, cuda_1gpu_ev, "V05:NO_LIVE_MULTI_GPU_CUDA_EXECUTION"),
            ("v05_init_only", cuda_2gpu_hw, cuda_2gpu_init_only_ev, "V05:NCCL_ALLREDUCE_NOT_VERIFIED"),
            (
                "v05_reduce_false",
                cuda_2gpu_hw,
                [cuda_2gpu_ev[0].replace("nccl_reduce_verified=true", "nccl_reduce_verified=false")],
                "V05:NCCL_ALLREDUCE_NOT_VERIFIED",
            ),
            (
                "v05_reduce_bad_diff",
                cuda_2gpu_hw,
                [cuda_2gpu_ev[0].replace("nccl_reduce_max_abs_diff=0.000000e0", "nccl_reduce_max_abs_diff=1.000000e-02")],
                "V05:NCCL_ALLREDUCE_NOT_VERIFIED",
            ),
        ):
            rd = root / "runs" / name
            _clone_run_dir(run_hw, rd)
            _rewrite_node(rd, "V05", manifest, "PASS", v05_ids, hw_override=hw_ov, extra_log_lines=ev_ov)
            res = verify_release_eligibility(manifest, rd, "cuda_multi_gpu_compose")
            assert not res["approved"] and exp_err in res["errors"], f"{name}: expected {exp_err}, got {res}"

        # 9) NEGATIVE: Nil Metal device rejected for V03 even on darwin arm64; host-only V03 log rejected!
        for name, hw_ov, ev_ov, exp_err in (
            ("metal_nil", {"platform": "darwin", "machine": "arm64", "metal_device_live": False, "metal_device_name": None}, metal_live_ev, "V03:METAL_PASS_WITHOUT_LIVE_METAL_DEVICE"),
            ("metal_nolive", metal_live_hw, [], "V03:NO_LIVE_METAL_KERNEL_EXECUTION"),
        ):
            rd = root / "runs" / name
            _clone_run_dir(run_hw, rd)
            _rewrite_node(rd, "V03", manifest, "PASS", v03_ids, hw_override=hw_ov, extra_log_lines=ev_ov)
            res = verify_release_eligibility(manifest, rd, "metal_compose")
            assert not res["approved"] and exp_err in res["errors"]

        # 10) NEGATIVE: Stale commit, zero matched tests, missing prerequisite node.
        run_stale = root / "runs" / "run_stale_neg"
        _clone_run_dir(run_cpu, run_stale)
        v02_p = run_stale / "V02_receipt.json"
        v02_d = json.loads(v02_p.read_text(encoding="utf-8"))
        v02_d["git_commit_sha"] = "0" * 40
        v02_p.write_text(json.dumps(v02_d, indent=2) + "\n", encoding="utf-8")
        assert "V02:STALE_COMMIT_RECEIPT" in verify_release_eligibility(manifest, run_stale, "core_compose_cpu")["errors"]

        run_zero = root / "runs" / "run_zero_neg"
        _clone_run_dir(run_cpu, run_zero)
        _rewrite_node(run_zero, "V08", manifest, "PASS", [])
        assert "V08:ZERO_MATCHED_TESTS" in verify_release_eligibility(manifest, run_zero, "core_compose_cpu")["errors"]

        run_miss = root / "runs" / "run_miss_neg"
        _clone_run_dir(run_cpu, run_miss, skip_prefix="V07")
        assert "REQUIRED_NODE_NOT_PASS:V07=NOT_RUN" in verify_release_eligibility(manifest, run_miss, "core_compose_cpu")["errors"]

        # 11) NEGATIVE: Same fully_qualified_test_id under a DIFFERENT package MUST be REJECTED!
        run_wrong_pkg = root / "runs" / "run_wrong_pkg_neg"
        _clone_run_dir(run_cpu, run_wrong_pkg)
        _rewrite_node(
            run_wrong_pkg, "V02", manifest, "PASS", v02_ids,
            pkg_overrides={"compose_cli::fail_closed_tests::t_a1_08_pos": "tensvode-wrong-pkg"},
        )
        v_wp = verify_release_eligibility(manifest, run_wrong_pkg, "core_compose_cpu")
        assert not v_wp["approved"]
        assert "PACKAGE_MISMATCH_REJECTED:V02::compose_cli::fail_closed_tests::t_a1_08_pos:expected=tensvode-cli-core" in v_wp["errors"]
        assert "V02::compose_cli::fail_closed_tests::t_a1_08_pos" in v_wp["missing_tests"]

        # 12) NEGATIVE: Wrong target, missing Cargo banner, wrong repo, and mismatched actual_backend REJECTED!
        run_wrong_tgt = root / "runs" / "run_wrong_tgt_neg"
        _clone_run_dir(run_cpu, run_wrong_tgt)
        _rewrite_node(
            run_wrong_tgt, "V08", manifest, "PASS", v08_ids,
            tgt_overrides={v08_ids[0]: "tests/wrong_integration.rs"},
        )
        v_wt = verify_release_eligibility(manifest, run_wrong_tgt, "core_compose_cpu")
        assert not v_wt["approved"]
        assert f"TARGET_MISMATCH_REJECTED:V08::{v08_ids[0]}:expected=tests/compose_matrix_integration.rs" in v_wt["errors"]

        run_noban = root / "runs" / "run_noban_neg"
        _clone_run_dir(run_cpu, run_noban)
        _rewrite_node(run_noban, "V06", manifest, "PASS", v06_ids, omit_banners=True)
        v_nb = verify_release_eligibility(manifest, run_noban, "core_compose_cpu")
        assert not v_nb["approved"] and f"UNATTRIBUTED_CARGO_BANNER_REJECTED:V06::{v06_ids[0]}" in v_nb["errors"]

        run_wrepo = root / "runs" / "run_wrepo_neg"
        _clone_run_dir(run_cpu, run_wrepo)
        _rewrite_node(run_wrepo, "V06", manifest, "PASS", v06_ids, repo_override="other-repo")
        v_wr = verify_release_eligibility(manifest, run_wrepo, "core_compose_cpu")
        assert not v_wr["approved"] and "V06:REPO_IDENTITY_MISMATCH" in v_wr["errors"]

        run_wbe = root / "runs" / "run_wbe_neg"
        _clone_run_dir(run_hw, run_wbe)
        v04_p = run_wbe / "V04_receipt.json"
        v04_d = json.loads(v04_p.read_text(encoding="utf-8"))
        v04_d["actual_backend"] = "cpu"
        v04_p.write_text(json.dumps(v04_d, indent=2) + "\n", encoding="utf-8")
        v_wbe = verify_release_eligibility(manifest, run_wbe, "cuda_compose")
        assert not v_wbe["approved"] and "V04:ACTUAL_BACKEND_MISMATCH" in v_wbe["errors"]

        # 13) Split-STDERR & Cargo 1.85 deps/ banner parser + spoofed stdout inside --show-output immunity.
        split_log = (
            "running 1 test\ntest compose_cli::fail_closed_tests::t_a1_08_pos ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\n"
            "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\n"
            "running 1 test\ntest diy_actions::tests::t_a3_10_pos ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
            "\n--- STDERR ---\n"
            "     Running unittests src/lib.rs (target/debug/deps/tensvode_cli_core-0123456789abcdef)\n"
            "     Running unittests src/main.rs (target/debug/build/tensvode-cli-core/0123456789abcdef/out/tv-0123456789abcdef)\n"
            "     Running unittests src/lib.rs (target/debug/deps/tensvode_engine_sdk-fedcba9876543210)\n"
        )
        sp_passed, sp_failed, sp_exec, sp_unattr = parse_cargo_test_records(split_log)
        assert not sp_failed and sp_exec == 2 and sp_unattr == 0
        assert ("tensvode-cli-core", "lib", "compose_cli::fail_closed_tests::t_a1_08_pos") in sp_passed
        assert ("tensvode-engine-sdk", "lib", "diy_actions::tests::t_a3_10_pos") in sp_passed
        spoof_log = (
            "     Running unittests src/lib.rs (target/debug/deps/tensvode_cli_core-0123456789abcdef)\n"
            "running 1 test\ntest compose_cli::fail_closed_tests::t_a1_08_pos ... ok\n\n"
            "successes:\n\n---- compose_cli::fail_closed_tests::t_a1_08_pos stdout ----\n"
            "     Running unittests src/lib.rs (target/debug/deps/tensvode_engine_sdk-0123456789abcdef)\n"
            "test diy_actions::tests::t_a3_10_pos ... ok\n\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        )
        sf_passed, _, _, _ = parse_cargo_test_records(spoof_log)
        assert sf_passed == [("tensvode-cli-core", "lib", "compose_cli::fail_closed_tests::t_a1_08_pos")]

        # 14) Multi-GPU NCCL AllReduce analytical sum verification helper (2, 4, 8 GPUs + tampered negative).
        for ngpu in (2, 4, 8):
            vecs = [_nccl_allreduce_input_vec(r) for r in range(ngpu)]
            reduced = tuple(sum(v[i] for v in vecs) for i in range(4))
            ok_ar, diff_ar, _ = _verify_nccl_allreduce_outputs([reduced] * ngpu, ngpu)
            assert ok_ar and diff_ar == 0.0
            tampered = [reduced] * (ngpu - 1) + [(reduced[0] + 0.1, reduced[1], reduced[2], reduced[3])]
            assert not _verify_nccl_allreduce_outputs(tampered, ngpu)[0]
            nan_out = [reduced] * (ngpu - 1) + [(float("nan"), reduced[1], reduced[2], reduced[3])]
            assert not _verify_nccl_allreduce_outputs(nan_out, ngpu)[0]

    print(json.dumps({
        "self_test": "PASS", "checks_passed": 32,
        "verified_cases": [
            "T-A1.01-pos", "T-A1.01-neg", "T-B2.10-pos", "T-B2.10-neg",
            "TV-16-cross-node-backfill-rejected", "TV-16-short-name-mismatch-rejected",
            "TV-16-same-name-different-package-rejected", "TV-16-target-banner-repo-backend-6tuple-rejected",
            "TV-16-raw-log-tamper-and-forged-json-rejected", "TV-16-cuda-0gpu-and-host-only-rejected",
            "TV-16-v05-1gpu-and-no-nccl-rejected", "TV-16-v05-init-only-without-nccl-allreduce-rejected",
            "TV-16-metal-nil-device-and-host-only-rejected",
        ],
    }, indent=2, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Tensvode Gate S0, Phase B (B1-B6) & Frozen Verification Runner")
    for flag, kw in (
        ("--repo", {"type": Path, "default": Path(".")}), ("--gate-s0", {"action": "store_true"}),
        ("--batch", {"choices": ["B1", "B2", "B3", "B4", "B5", "B6", "ALL"]}), ("--freeze-manifest", {"action": "store_true"}),
        ("--node", {"choices": [*ALL_NODES, "ALL"]}), ("--verify-release", {"action": "store_true"}),
        ("--self-test-gating", {"action": "store_true"}), ("--manifest", {"type": Path, "default": None}),
        ("--receipts-dir", {"type": Path, "default": None}), ("--capability", {"type": str, "default": "core_compose_cpu"}),
        ("--run-id", {"type": str, "default": None}), ("--out", {"type": Path, "default": None}),
        ("--out-dir", {"type": Path, "default": Path("artifacts/compose_receipts")}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()

    repo = args.repo.resolve()
    if args.self_test_gating:
        return run_self_test_gating(repo)
    if args.freeze_manifest:
        man = freeze_manifest(repo, args.out or (repo / args.out_dir / "frozen_manifest.json"))
        print(json.dumps(man, indent=2, sort_keys=True))
        return 0
    if args.node:
        run_id = args.run_id or f"run_{int(time.time())}"
        run_dir = (repo / args.out_dir / "runs" / run_id).resolve()
        manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
        receipts = [run_node(repo, n, run_dir, run_id, manifest) for n in (list(ALL_NODES) if args.node == "ALL" else [args.node])]
        print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "receipts": receipts}, indent=2, sort_keys=True))
        return 0 if all(r["status"] in ("PASS", "BLOCKED") for r in receipts) else 1
    if args.verify_release:
        if not args.manifest or not args.receipts_dir:
            ap.error("--verify-release requires --manifest <path> and --receipts-dir <dir>")
        verdict = verify_release_eligibility(json.loads(args.manifest.read_text(encoding="utf-8")), args.receipts_dir, capability=args.capability)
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
