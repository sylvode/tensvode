#!/usr/bin/env python3
"""Tensvode quant/v1 Strict Verification Runner, Manifest Generator, Discovery & Anti-Spoofing Auditor.

Covers tickets Q46, Q48, Q52, Q64, Q80 across V01..V08 and DS01..DS12. Python 3 stdlib only.
"""
from __future__ import annotations

import argparse, ctypes, hashlib, json, math, os, platform, re, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    from pip._vendor import tomli as tomllib  # type: ignore[no-redef]

PROFILE_QUANT_V1 = "quant/v1"
MANIFEST_SCHEMA_V1 = "quant-manifest/v1"
RECEIPT_SCHEMA_V1 = "quant/v1"
F12_INDEX_SCHEMA_V1 = "f12_index/v1"
CAPABILITIES_SCHEMA_V1 = "tv-capabilities-v1"
EXPECTED_WORKSPACE_MEMBERS = 228
MAX_WHITELIST_EDGES = 40
MIN_TOTAL_CHECKS = 160
CONTEXT_BASELINE_TOKENS = 1_048_576
DEFAULT_TOOLCHAIN = "1.100.1"
PROD_GATE_MAX_DELTA_NLL_UB = 0.03
PROD_GATE_MAX_CODE_EXEC_DROP_PP = 2.0

ALL_NODES = ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08")
VALID_STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
VALID_EVIDENCE_LEVELS = ("hardware_measured", "unit_verified", "SIMULATED", "static_only")
ALL_TICKETS_80 = tuple(f"Q{i:02d}" for i in range(1, 81))
NODE_DAG = {
    "V01": [], "V02": ["V01"], "V03": ["V02"], "V04": ["V02", "V03"],
    "V05": ["V02", "V03"], "V06": ["V02", "V03", "V05"], "V07": ["V05", "V06"],
    "V08": ["V01", "V02", "V03", "V04", "V05", "V06", "V07"],
}
NODE_DS_CASES = {
    "V01": ["DS01"], "V02": ["DS02", "DS03"], "V03": ["DS04", "DS05"], "V04": ["DS06", "DS07", "DS08"],
    "V05": ["DS09"], "V06": ["DS10"], "V07": ["DS11"], "V08": ["DS12"],
}

# Canonical 64 `.v1` operators matching `quant/quant-core/src/ops_id.rs` (§5.1).
OPERATORS_V1_64: tuple[str, ...] = tuple(
    "format.resolve.v1 block.validate.v1 bits.pack.v1 bits.unpack.v1 weight.quantize.v1 weight.dequantize.v1 "
    "weight.requantize.v1 layout.repack.v1 float.cast.v1 nf4.lookup.v1 scale.nested.v1 nvfp4.micro_scale.v1 "
    "affine.decode.v1 activation.quantize.v1 activation.dequantize.v1 channel.scale_pair.v1 rotation.forward.v1 "
    "rotation.inverse.v1 residual.fit.v1 residual.merge.v1 vq.train.v1 vq.assign.v1 vq.gather.v1 dot.grouped.v1 "
    "linear.gemv.v1 linear.gemm.v1 linear.fused.v1 alias.project.v1 table.gather.v1 moe.bucket.v1 moe.gate_up.v1 "
    "moe.down.v1 moe.reduce.v1 channel.select.v1 kv.encode.v1 kv.decode.v1 kv.slot_rebind.v1 stats.observe.v1 "
    "stats.score.v1 plan.select.v1 plan.lower.v1 package.seal.v1 package.verify.v1 package.stream_verify.v1 "
    "qat.fake_quant.v1 qat.ste.v1 recovery.compare.v1 bench.replay.v1 vq.pair_pack.v1 gptq.fit_block.v1 "
    "correction.fit.v1 correction.apply.v1 expert.resolve_slots.v1 expert.replay_trace.v1 draft.verify_commit.v1 "
    "head.reduce_candidates.v1 ds.decode_source.v1 ds.route.v1 ds.attend.v1 ds.hc_mix.v1 engram.lookup_ids.v1 "
    "engram.verify_pages.v1 engram.inject.v1 ldlq.fit_pairs.v1".split()
)

OPERATORS_PHASE1_EXT_4: tuple[str, ...] = (
    "residual.ortho_project.v1", "attn.sink_calibrate.v1", "residual.evidence_steer.v1", "rotation.cayley_fit.v1",
)

# Exact Q01..Q80 primary verification node mapping (§13.1-§13.5).
NODE_TICKETS: dict[str, tuple[str, ...]] = {
    "V01": tuple("Q01 Q02 Q07 Q08 Q18 Q46 Q49".split()),
    "V02": tuple("Q03 Q04 Q05 Q06 Q09 Q10 Q11 Q12 Q13 Q14 Q15 Q23 Q27 Q53 Q55 Q56 Q66 Q68 Q70".split()),
    "V03": tuple("Q16 Q17 Q19 Q20 Q21 Q35 Q44 Q57 Q65 Q67 Q69 Q71 Q73 Q74".split()),
    "V04": tuple("Q22 Q25 Q26 Q28 Q29 Q30 Q31 Q32 Q33 Q34 Q50 Q51 Q59 Q60 Q61 Q62 Q72 Q75 Q77".split()),
    "V05": tuple("Q37 Q38 Q39 Q54".split()),
    "V06": tuple("Q24 Q40 Q45 Q58 Q76 Q79".split()),
    "V07": ("Q41",),
    "V08": tuple("Q36 Q42 Q43 Q47 Q48 Q52 Q63 Q64 Q78 Q80".split()),
}
TICKET_TO_NODE = {t: n for n, ts in NODE_TICKETS.items() for t in ts}
DEFECT_TO_TICKET = {"01": "Q03", "02": "Q04", "03": "Q05", "04": "Q06", "05": "Q51", "06": "Q28", "07": "Q09", "08": "Q07", "09": "Q18", "10": "Q65"}
QUALITY_TICKETS = frozenset("Q10 Q13 Q39 Q40 Q41 Q45 Q54 Q55 Q76 Q79".split())
FP_TICKETS = frozenset("Q04 Q05 Q06 Q11 Q14 Q15 Q20 Q21 Q27 Q28 Q29 Q30 Q31 Q32 Q34 Q37 Q50 Q51 Q53 Q56 Q59 Q60 Q66 Q68 Q69 Q70 Q75 Q77".split())
METAL_LIVE_PACKAGES = frozenset(("tensvode-metal-kernels", "tensvode-metal-quant"))

V01_STATIC_SCRIPTS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("v01_script::check_source_limits", "scripts/check_source_limits.py", ("--self-test",), "Q49"),
    ("v01_script::check_dep_dag", "scripts/check_dep_dag.py", ("--self-test",), "Q01"),
    ("v01_script::oracle", "scripts/oracle.py", (), "Q46"),
    ("v01_script::a_to_b_contracts", "artifacts/a_to_b_contracts/check_contracts.py", (), "Q52"),
    ("v01_script::verify_96gib_ledger", "quant/fixtures/verify_96gib_ledger.py", (), "Q23"),
    ("v01_script::verify_ds41_invariants", "quant/fixtures/verify_ds41_invariants.py", ("--check-fixtures",), "Q65"),
)
GOVERNANCE_GATE_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    ("V01", "gate::t_q49_source_limits_pos", "Q49", "pos", "script", "scripts/check_source_limits.py", "DS01"),
    ("V01", "gate::t_q49_source_limits_neg", "Q49", "neg", "script", "scripts/check_source_limits.py", "DS01"),
    ("V01", "gate::t_q01_dep_dag_229_pos", "Q01", "pos", "script", "scripts/check_dep_dag.py", "DS01"),
    ("V01", "gate::t_q01_dep_dag_reverse_edges_neg", "Q01", "neg", "script", "scripts/check_dep_dag.py", "DS01"),
    ("V01", "gate::t_q46_discovery_and_contracts_pos", "Q46", "pos", "gate", "scripts/run_quant_batches.py", "DS01"),
    ("V01", "gate::t_q46_anti_simulation_fail_closed_neg", "Q46", "neg", "gate", "scripts/run_quant_batches.py", "DS01"),
    ("V08", "gate::t_q52_capabilities_receipt_backed_pos", "Q52", "pos", "gate", "artifacts/a_to_b_contracts/check_contracts.py", "DS12"),
    ("V08", "gate::t_q52_unbacked_capability_claim_neg", "Q52", "neg", "gate", "docs/CAPABILITIES.json", "DS12"),
    ("V08", "gate::t_q48_release_freeze_bundle_pos", "Q48", "pos", "gate", "scripts/run_quant_batches.py", "DS12"),
    ("V08", "gate::t_q48_dirty_tree_and_in_tree_receipt_neg", "Q48", "neg", "gate", "scripts/run_quant_batches.py", "DS12"),
)
ABSENT_HW_TARGET_META: tuple[tuple[str, str, str, str], ...] = (
    ("cuda", "Q29", "DS06", "NO_LIVE_CUDA_GPU_DETECTED"),
    ("cuda_multi_gpu", "Q34", "DS06", "REQUIRES_2_PLUS_CUDA_GPUS_AND_NCCL"),
    ("rocm", "Q30", "DS06", "NO_LIVE_ROCM_HIP_GPU_DETECTED"),
    ("vulkan_hw", "Q31", "DS06", "NO_NATIVE_VULKAN_HARDWARE_ADAPTER_VERIFIED"),
    ("intel_l0", "Q32", "DS06", "NO_LIVE_INTEL_LEVEL_ZERO_GPU_DETECTED"),
    ("ascend_cann", "Q32", "DS06", "NO_LIVE_ASCEND_CANN_NPU_DETECTED"),
    ("ane_live", "Q59", "DS06", "ANE_PLACEMENT_ATTRIBUTION_NOT_HARDWARE_MEASURED"),
    ("ds41_full_510gb_snapshot", "Q72", "DS07", "FULL_510GB_DS41_SNAPSHOT_NOT_MOUNTED"),
)
SIMULATED_MARKERS = ("simulated", "swiftshader", "llvmpipe", "lavapipe", "softpipe", "mock", "stub", "host-sim", "host_sim", "software_rasterizer", "software rasterizer")
HOST_PATH_PATTERNS = ("/Users/", "/home/", "C:\\Users\\", "/private/var/folders/")

QUANT_TEST_FN_RE = re.compile(r"^(t_q(0[1-9]|[1-7][0-9]|80)(?:_|$)|t_d(0[1-9]|10)(?:_|$)|d(0[1-9]|10)_|q56_|metal_ds_quant_live_gpu)")
RUST_TEST_ATTR_FN_RE = re.compile(r"#\[test\]\s*(?:#\[[^\]]+\]\s*)*fn\s+([A-Za-z0-9_]+)")
OPS_ID_NAME_RE = re.compile(r'name:\s*"([a-z0-9_.]+\.v1)"')
WHITELIST_PAIR_RE = re.compile(r'\(\s*"(tensvode-[^"]+)"\s*,\s*"(tensvode-quant-[^"]+)"\s*\)')
CARGO_BANNER_UNIT_RE = re.compile(r"^\s*Running\s+unittests\s+(\S+)\s+\(([^)]+)\)\s*$")
CARGO_BANNER_BIN_RE = re.compile(r"^\s*Running\s+(\S+\.rs)\s+\(([^)]+)\)\s*$")
CARGO_BUILD_PKG_RE = re.compile(r"/build/([^/]+)/[0-9a-fA-F]{8,}/out/")
CARGO_BIN_HASH_SUFFIX_RE = re.compile(r"-[0-9a-fA-F]{8,}$")
CARGO_LIST_LINE_RE = re.compile(r"^([A-Za-z0-9_:\-]+):\s+test\s*$")
TEST_LINE_RE = re.compile(r"^test\s+([A-Za-z0-9_:\-]+)\s+\.\.\.\s+(ok|FAILED|ignored)\b")
RESULT_SUMMARY_RE = re.compile(r"^test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;")
RUNNING_COUNT_RE = re.compile(r"^running\s+(\d+)\s+tests?\b")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def tvq1_domain_hash(tag: str, payload: bytes) -> str:
    return sha256_bytes(b"TVQ1:" + tag.encode("utf-8") + b"\x00" + payload)

def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def load_json_strict(path: Path) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"DUPLICATE_JSON_KEY:{k}")
            out[k] = v
        return out
    def _no_nf(tok: str) -> Any:
        raise ValueError(f"NONFINITE_JSON_LITERAL:{tok}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups, parse_constant=_no_nf)

HOST_PATH_RE = re.compile(r"(?:/Users/|/home/|/private/var/folders/|C:\\Users\\)[^\s\"',:;)}\]]*")

def sanitize_host_text(text: str) -> str:
    text = HOST_PATH_RE.sub("<redacted_host_path>", text)
    for pat in HOST_PATH_PATTERNS:
        if pat in text:
            text = text.replace(pat, "<redacted>/")
    return text

def has_host_path(text: str | None) -> bool:
    return isinstance(text, str) and any(p in text for p in HOST_PATH_PATTERNS)

def looks_simulated(text: str | None) -> bool:
    return isinstance(text, str) and bool(text.strip()) and any(m in text.strip().lower() for m in SIMULATED_MARKERS)

def bounded_case_id(prefix: str, fqid: str) -> str:
    raw = f"{prefix}{fqid}"
    return raw if len(raw) <= 128 else f"{raw[:119]}#{sha256_bytes(raw.encode('utf-8'))[:8]}"

def _case_outcome(
    case_id: str, work_order: str, ds_case: str | None, acceptance_kind: str, status: str,
    elapsed_ms: int, expected_rc: int | None = 0, observed_rc: int | None = 0, failure_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id, "work_order": work_order, "ds_case": ds_case, "acceptance_kind": acceptance_kind,
        "status": status, "expected_exit_code": expected_rc, "observed_exit_code": observed_rc,
        "elapsed_ms": elapsed_ms, "failure_reason": failure_reason,
    }

def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0

def run_cmd_merged(cmd: list[str], cwd: Path) -> tuple[int, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout, time.monotonic() - t0

def cargo_prefix(toolchain: str) -> list[str]:
    return ["cargo", f"+{toolchain}"] if toolchain else ["cargo"]

def git_info(repo: Path) -> dict[str, Any]:
    rc_c, commit, _, _ = run_cmd(["git", "rev-parse", "HEAD"], repo)
    rc_t, tree, _, _ = run_cmd(["git", "rev-parse", "HEAD^{tree}"], repo)
    rc_s, status_out, _, _ = run_cmd(["git", "status", "--porcelain"], repo)
    c_sha = commit.strip() if rc_c == 0 else "0" * 40
    t_sha = tree.strip() if rc_t == 0 else "0" * 40
    return {
        "candidate_git_sha": c_sha, "git_tree_sha": t_sha,
        "candidate_sha256": tvq1_domain_hash("candidate_v1", f"{c_sha}\n{t_sha}".encode("utf-8")),
        "dirty_tree": bool(status_out.strip()) if rc_s == 0 else True,
    }

def detect_host_memory_bytes() -> int:
    try:
        if sys.platform == "darwin":
            p = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
            if p.returncode == 0 and p.stdout.strip().isdigit():
                return int(p.stdout.strip())
        elif hasattr(os, "sysconf"):
            pages, psize = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(psize, int) and pages > 0 and psize > 0:
                return pages * psize
    except Exception:
        pass
    return 0

def probe_metal_device() -> tuple[bool, str | None]:
    """Probe live Apple Metal GPU via MTLCreateSystemDefaultDevice() (never guessed from OS/arch)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False, None
    dev, cf = 0, None
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.argtypes, metal.MTLCreateSystemDefaultDevice.restype = [], ctypes.c_void_p
        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return False, None
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.argtypes, objc.sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
        addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(addr)
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(addr)
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFRelease.argtypes, cf.CFRelease.restype = [ctypes.c_void_p], None
        ns_name = msg_ptr(dev, objc.sel_registerName(b"name"))
        raw = msg_cstr(ns_name, objc.sel_registerName(b"UTF8String")) if ns_name else None
        name = raw.decode("utf-8", errors="replace").strip() if raw else ""
        return (False, None) if (not name or looks_simulated(name)) else (True, name)
    except Exception:
        return False, None
    finally:
        if dev and cf is not None:
            try:
                cf.CFRelease(dev)
            except Exception:
                pass

def probe_absent_hardware_targets() -> dict[str, dict[str, Any]]:
    """Honestly probe non-Metal hardware targets; absent targets ALWAYS report BLOCKED."""
    cuda_gpus = 0
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=3)
        if p.returncode == 0:
            cuda_gpus = sum(1 for ln in p.stdout.splitlines() if len(ln.split(",", 1)) == 2 and ln.split(",", 1)[0].strip().isdigit() and not looks_simulated(ln.split(",", 1)[1]))
    except Exception:
        pass
    nccl_ok = False
    if sys.platform.startswith("linux"):
        for cand in ("libnccl.so.2", "/usr/local/cuda/lib64/libnccl.so.2"):
            try:
                ctypes.CDLL(cand)
                nccl_ok = True
                break
            except OSError:
                continue
    snap = os.environ.get("TV_DS41_SNAPSHOT_DIR", "").strip()
    present = {
        "cuda": cuda_gpus >= 1, "cuda_multi_gpu": cuda_gpus >= 2 and nccl_ok,
        "rocm": Path("/opt/rocm/lib/libamdhip64.so").is_file(), "vulkan_hw": False,
        "intel_l0": Path("/usr/lib/x86_64-linux-gnu/libze_loader.so.1").is_file(),
        "ascend_cann": Path("/usr/local/Ascend").is_dir(), "ane_live": False,
        "ds41_full_510gb_snapshot": bool(snap and (Path(snap) / "model.safetensors.index.json").is_file()),
    }
    return {
        t: {"target": t, "work_order": wo, "ds_case": ds, "status": "BLOCKED", "evidence_level": "blocked",
            "blocked_reason": (f"{t.upper()}_LIVE_HARNESS_NOT_EXECUTED_IN_LOCAL_RUN" if present[t] else reason)}
        for t, wo, ds, reason in ABSENT_HW_TARGET_META
    }

def enforce_out_of_tree_path(repo: Path, out_dir: Path, allow_in_tree_scratch: bool) -> None:
    """Reject writing receipts inside tracked Git paths unless --allow-in-tree-scratch is passed."""
    repo_root, out_res = repo.resolve(), out_dir.resolve()
    try:
        rel = out_res.relative_to(repo_root)
    except ValueError:
        return
    if rel.parts and rel.parts[0] == ".git":
        raise ValueError(f"OUT_OF_TREE_RECEIPT_VIOLATION: refusing to write inside .git ({rel.as_posix()})")
    rc, ls_out, _, _ = run_cmd(["git", "ls-files"], repo_root)
    tracked = {ln.strip() for ln in ls_out.splitlines() if ln.strip()} if rc == 0 else set()
    tracked_dirs, tracked_tops = set(), set()
    for tf in tracked:
        parts = Path(tf).parts
        if len(parts) > 1:
            tracked_tops.add(parts[0])
            tracked_dirs.update("/".join(parts[:i]) for i in range(1, len(parts)))
    rel_p = rel.as_posix()
    if (rel == Path(".") or rel_p in tracked or rel_p in tracked_dirs or (bool(rel.parts) and rel.parts[0] in tracked_tops)) and not allow_in_tree_scratch:
        raise ValueError(f"OUT_OF_TREE_RECEIPT_VIOLATION: --out resolves inside tracked Git path `{rel_p}`; use `release/<sha>/` or `/tmp/...` (or --allow-in-tree-scratch)")

def load_workspace_members(repo: Path) -> tuple[list[str], dict[str, str], dict[str, str]]:
    members = list(tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["members"])
    dir_to_pkg, ident_to_pkg = {}, {}
    for m in members:
        pname = str(tomllib.loads((repo / m / "Cargo.toml").read_text(encoding="utf-8"))["package"]["name"])
        dir_to_pkg[m] = ident_to_pkg[pname] = ident_to_pkg[pname.replace("-", "_")] = pname
    return members, dir_to_pkg, ident_to_pkg

def read_ops_from_rust_source(repo: Path) -> list[str]:
    p = repo / "quant" / "quant-core" / "src" / "ops_id.rs"
    return OPS_ID_NAME_RE.findall(p.read_text(encoding="utf-8")) if p.is_file() else list(OPERATORS_V1_64)

def ops_id_rs_matches(repo: Path) -> bool:
    return tuple(read_ops_from_rust_source(repo)) in (OPERATORS_V1_64, OPERATORS_V1_64 + OPERATORS_PHASE1_EXT_4)

def count_dep_dag_whitelist_edges(repo: Path) -> int:
    p = repo / "scripts" / "check_dep_dag.py"
    if not p.is_file():
        return MAX_WHITELIST_EDGES
    m = re.search(r"ALLOWED_EXISTING_TO_QUANT_EDGES.*?=\s*\{(.*?)\n\}", p.read_text(encoding="utf-8"), re.DOTALL)
    return len(set(WHITELIST_PAIR_RE.findall(m.group(1)))) if m else MAX_WHITELIST_EDGES

def parse_cargo_banner_pkg(line: str, ident_to_pkg: dict[str, str], fallback_pkg: str | None) -> tuple[str, str] | None:
    if (m_u := CARGO_BANNER_UNIT_RE.match(line)) is not None:
        src, bpath = m_u.group(1).replace("\\", "/"), m_u.group(2).replace("\\", "/")
        tgt = "lib" if (src == "src/lib.rs" or src.endswith("/src/lib.rs") or src == "lib.rs") else src
        if (m_b := CARGO_BUILD_PKG_RE.search(bpath)) is not None:
            return ident_to_pkg.get(m_b.group(1), m_b.group(1)), tgt
        stem = CARGO_BIN_HASH_SUFFIX_RE.sub("", bpath.rsplit("/", 1)[-1].removesuffix(".exe"))
        return ident_to_pkg.get(stem, fallback_pkg or stem.replace("_", "-")), tgt
    if (m_bin := CARGO_BANNER_BIN_RE.match(line)) is not None:
        m_b = CARGO_BUILD_PKG_RE.search(m_bin.group(2).replace("\\", "/"))
        return (ident_to_pkg.get(m_b.group(1), m_b.group(1)) if m_b else (fallback_pkg or "")), m_bin.group(1).replace("\\", "/")
    return None

def parse_cargo_list_output(merged: str, ident_to_pkg: dict[str, str], fallback_pkg: str | None = None) -> dict[str, list[str]]:
    listed: dict[str, list[str]] = {}
    cur_pkg, cur_tgt = fallback_pkg or "", "lib"
    for raw in merged.splitlines():
        line = raw.rstrip("\r\n")
        if (banner := parse_cargo_banner_pkg(line, ident_to_pkg, fallback_pkg)) is not None:
            cur_pkg, cur_tgt = banner
            listed.setdefault(cur_pkg, [])
        elif (m := CARGO_LIST_LINE_RE.match(line)) is not None and cur_pkg and cur_tgt == "lib":
            listed.setdefault(cur_pkg, []).append(m.group(1))
    return listed

def parse_cargo_run_output(
    merged: str, ident_to_pkg: dict[str, str], fallback_pkg: str | None = None
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]], set[tuple[str, str, str]], int]:
    """3-state parser (IDLE -> LISTING -> OUTPUT -> IDLE) immune to spoofed stdout lines."""
    passed, failed, ignored = set(), set(), set()
    state, cur_pkg, cur_tgt, line_exec = "IDLE", fallback_pkg or "", "lib", 0
    for raw in merged.splitlines():
        line = raw.rstrip("\r\n")
        if state == "IDLE":
            if (b := parse_cargo_banner_pkg(line, ident_to_pkg, fallback_pkg)) is not None:
                cur_pkg, cur_tgt = b
            elif RUNNING_COUNT_RE.match(line):
                state = "LISTING"
        elif state == "LISTING":
            if line.strip() in ("successes:", "failures:"):
                state = "OUTPUT"
            elif RESULT_SUMMARY_RE.match(line):
                state = "IDLE"
            elif (m := TEST_LINE_RE.match(line)) is not None:
                rec = (cur_pkg, cur_tgt, m.group(1))
                if m.group(2) == "ok":
                    line_exec += 1; passed.add(rec)
                elif m.group(2) == "FAILED":
                    line_exec += 1; failed.add(rec)
                else:
                    ignored.add(rec)
        elif RESULT_SUMMARY_RE.match(line):
            state = "IDLE"
    return passed, failed, ignored, max(line_exec, sum(int(m.group(1)) + int(m.group(2)) for m in RESULT_SUMMARY_RE.finditer(merged)))

def query_cargo_lists_for_packages(repo: Path, packages: list[str], ident_to_pkg: dict[str, str], toolchain: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    pkgs = sorted(set(packages))
    if not pkgs:
        return {}, {}
    base = cargo_prefix(toolchain) + ["test", *[x for p in pkgs for x in ("-p", p)], "--lib", "--locked", "--no-default-features", "--", "--list"]
    fb = pkgs[0] if len(pkgs) == 1 else None
    rc1, out1, _ = run_cmd_merged(base, repo)
    if rc1 != 0:
        raise RuntimeError(f"cargo --list failed (rc={rc1}): {sanitize_host_text(out1[-1200:])}")
    rc2, out2, _ = run_cmd_merged(base + ["--ignored"], repo)
    if rc2 != 0:
        raise RuntimeError(f"cargo --list --ignored failed (rc={rc2}): {sanitize_host_text(out2[-1200:])}")
    return parse_cargo_list_output(out1, ident_to_pkg, fb), parse_cargo_list_output(out2, ident_to_pkg, fb)

def classify_rust_test(fqid: str) -> tuple[str, str, str, str] | None:
    leaf = fqid.rsplit("::", 1)[-1]
    if not QUANT_TEST_FN_RE.match(leaf):
        return None
    if (m_q := re.match(r"^t_q(0[1-9]|[1-7][0-9]|80)(?:_|$)", leaf)) is not None:
        ticket = f"Q{m_q.group(1)}"
        node = TICKET_TO_NODE[ticket]
        pol = "neg" if (re.search(r"(^|_)neg(_|$)", leaf) and not re.search(r"(^|_)pos(_|$)", leaf)) else "pos"
    elif (m_td := re.match(r"^t_d(0[1-9]|10)(?:_|$)", leaf)) is not None:
        ticket, node, pol = DEFECT_TO_TICKET[m_td.group(1)], "V02", ("neg" if re.search(r"(^|_)neg(_|$)", leaf) else "pos")
    elif (m_d := re.match(r"^d(0[1-9]|10)_", leaf)) is not None:
        d_num, low = m_d.group(1), leaf.lower()
        ticket, node = DEFECT_TO_TICKET[d_num], ("V04" if d_num == "06" else "V02")
        has_neg = any(k in low for k in ("reject", "refusal", "fails", "neg"))
        has_pos = any(k in low for k in ("roundtrip", "match", "parses", "exhaustive", "standard", "slice_reads"))
        pol = "both" if (has_pos and has_neg) else ("neg" if has_neg else "pos")
    elif leaf.startswith("q56_"):
        ticket, node, pol = "Q56", "V02", "pos"
    elif leaf.startswith("metal_ds_quant_live_gpu"):
        ticket, node, pol = "Q75", "V04", "pos"
    else:
        return None
    return ticket, node, pol, ("quality" if ticket in QUALITY_TICKETS else ("fp" if ticket in FP_TICKETS else "exact"))

def verify_ticket_polarity_coverage(checks: list[dict[str, Any]]) -> list[str]:
    errors, pos_set, neg_set = [], set(), set()
    for chk in checks:
        wo, pol = chk.get("work_order"), chk.get("polarity")
        if wo not in TICKET_TO_NODE:
            errors.append(f"UNKNOWN_WORK_ORDER:{wo}")
            continue
        if pol in ("pos", "both"):
            pos_set.add(wo)
        if pol in ("neg", "both"):
            neg_set.add(wo)
    errors.extend(f"MISSING_POS_CHECK:{t}" for t in ALL_TICKETS_80 if t not in pos_set)
    errors.extend(f"MISSING_NEG_CHECK:{t}" for t in ALL_TICKETS_80 if t not in neg_set)
    if len(checks) < MIN_TOTAL_CHECKS:
        errors.append(f"TOO_FEW_CHECKS:{len(checks)}<{MIN_TOTAL_CHECKS}")
    return errors

def validate_manifest_structure(manifest: dict[str, Any], repo: Path | None = None) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema") != MANIFEST_SCHEMA_V1:
        errors.append(f"INVALID_MANIFEST_SCHEMA:{manifest.get('schema')}")
    if manifest.get("profile") != PROFILE_QUANT_V1:
        errors.append(f"INVALID_MANIFEST_PROFILE:{manifest.get('profile')}")
    if manifest.get("manifest_sha256") != canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        errors.append("MANIFEST_SHA256_MISMATCH")
    ops = manifest.get("operators_v1")
    if not isinstance(ops, list) or len(ops) != 64 or len(set(ops)) != 64 or tuple(ops) != OPERATORS_V1_64:
        errors.append("INVALID_OPERATORS_V1_64")
    elif repo is not None and not ops_id_rs_matches(repo):
        errors.append("OPERATORS_V1_DRIFT_FROM_OPS_ID_RS")
    tickets = manifest.get("tickets")
    if not isinstance(tickets, list) or len(tickets) != 80 or set(tickets) != set(ALL_TICKETS_80):
        errors.append("INVALID_TICKETS_80")
    if manifest.get("expected_workspace_members") != EXPECTED_WORKSPACE_MEMBERS:
        errors.append(f"INVALID_WORKSPACE_MEMBER_COUNT:{manifest.get('expected_workspace_members')}")
    if int(manifest.get("max_whitelist_edges", 999)) > MAX_WHITELIST_EDGES or int(manifest.get("actual_whitelist_edges", 999)) > MAX_WHITELIST_EDGES:
        errors.append("WHITELIST_LIMIT_EXCEEDED")
    checks = manifest.get("checks")
    if not isinstance(checks, list):
        return errors + ["MISSING_CHECKS_LIST"]
    seen_ids, seen_rust = set(), set()
    for chk in checks:
        cid = chk.get("check_id")
        if not isinstance(cid, str) or cid in seen_ids:
            errors.append(f"DUPLICATE_OR_INVALID_CHECK_ID:{cid}")
            continue
        seen_ids.add(cid)
        if chk.get("designated_node") not in ALL_NODES:
            errors.append(f"INVALID_NODE:{cid}:{chk.get('designated_node')}")
        if chk.get("kind") == "rust_test":
            rk = (str(chk.get("package", "")), str(chk.get("fully_qualified_test_id", "")))
            if rk in seen_rust:
                errors.append(f"DUPLICATE_RUST_TEST_IN_MANIFEST:{rk[0]}::{rk[1]}")
            seen_rust.add(rk)
    return errors + verify_ticket_polarity_coverage(checks)

def verify_exact_discovery_counts(
    rust_checks: list[dict[str, Any]], listed_by_pkg: dict[str, list[str]], ignored_by_pkg: dict[str, list[str]]
) -> tuple[list[str], int, int]:
    errors, discovered, ignored_hits = [], 0, 0
    for chk in rust_checks:
        pkg, fqid = chk["package"], chk["fully_qualified_test_id"]
        cnt = listed_by_pkg.get(pkg, []).count(fqid)
        if cnt == 0:
            errors.append(f"ZERO_MATCH_DISCOVERY:{pkg}::{fqid}")
        elif cnt > 1:
            errors.append(f"AMBIGUOUS_MULTI_MATCH_DISCOVERY:{pkg}::{fqid}:count={cnt}")
        elif fqid in ignored_by_pkg.get(pkg, []):
            ignored_hits += 1; errors.append(f"IGNORED_TEST_DISCOVERY:{pkg}::{fqid}")
        else:
            discovered += 1
    return errors, discovered, ignored_hits

def generate_manifest(repo: Path, out_path: Path, toolchain: str) -> dict[str, Any]:
    members, dir_to_pkg, ident_to_pkg = load_workspace_members(repo)
    if len(members) != EXPECTED_WORKSPACE_MEMBERS or len(set(members)) != EXPECTED_WORKSPACE_MEMBERS:
        raise RuntimeError(f"Expected {EXPECTED_WORKSPACE_MEMBERS} unique workspace members, got {len(members)}")
    if not ops_id_rs_matches(repo):
        raise RuntimeError("quant/quant-core/src/ops_id.rs drifted from OPERATORS_V1_64")
    whitelist_count = count_dep_dag_whitelist_edges(repo)
    if whitelist_count > MAX_WHITELIST_EDGES:
        raise RuntimeError(f"Whitelist edges {whitelist_count} exceeds cap {MAX_WHITELIST_EDGES}")

    candidate_pkgs = {
        pkg for m_dir, pkg in dir_to_pkg.items()
        if m_dir.startswith("quant/") or (
            (repo / m_dir / "src").is_dir() and any(
                QUANT_TEST_FN_RE.match(m.group(1))
                for rs in (repo / m_dir / "src").rglob("*.rs")
                for m in RUST_TEST_ATTR_FN_RE.finditer(rs.read_text(encoding="utf-8", errors="ignore"))
            )
        )
    }
    listed_by_pkg, ignored_by_pkg = query_cargo_lists_for_packages(repo, sorted(candidate_pkgs), ident_to_pkg, toolchain)
    checks: list[dict[str, Any]] = []
    for pkg in sorted(listed_by_pkg):
        ign_set, seen = set(ignored_by_pkg.get(pkg, [])), set()
        for fqid in listed_by_pkg[pkg]:
            cls = classify_rust_test(fqid)
            if cls is None:
                continue
            if fqid in seen:
                raise RuntimeError(f"AMBIGUOUS_MULTI_MATCH_DISCOVERY:{pkg}::{fqid}")
            if fqid in ign_set:
                raise RuntimeError(f"IGNORED_TEST_DISCOVERY:{pkg}::{fqid}")
            seen.add(fqid)
            wo, node, pol, acc = cls
            checks.append({
                "acceptance_kind": acc, "check_id": f"{node}::{pkg}::{fqid}", "designated_node": node,
                "ds_case": NODE_DS_CASES[node][0], "fully_qualified_test_id": fqid, "kind": "rust_test",
                "metal_live_eligible": (node == "V04" and pkg in METAL_LIVE_PACKAGES),
                "package": pkg, "polarity": pol, "target": "lib", "work_order": wo,
            })
    for node, fqid, wo, pol, kind, script, ds in GOVERNANCE_GATE_SPECS:
        checks.append({
            "acceptance_kind": "exact", "check_id": f"{node}::{fqid}", "designated_node": node, "ds_case": ds,
            "fully_qualified_test_id": fqid, "kind": kind, "metal_live_eligible": False,
            "package": "tensvode-gate-quant", "polarity": pol, "script": script, "target": kind, "work_order": wo,
        })
    checks.sort(key=lambda c: (c["designated_node"], c["work_order"], c["package"], c["fully_qualified_test_id"]))
    rust_count = sum(1 for c in checks if c["kind"] == "rust_test")
    body = {
        "schema": MANIFEST_SCHEMA_V1, "profile": PROFILE_QUANT_V1, "repo": "tensvode", "toolchain": toolchain,
        "context_baseline_tokens": CONTEXT_BASELINE_TOKENS, "expected_workspace_members": EXPECTED_WORKSPACE_MEMBERS,
        "max_whitelist_edges": MAX_WHITELIST_EDGES, "actual_whitelist_edges": whitelist_count,
        "operators_v1": list(OPERATORS_V1_64), "tickets": list(ALL_TICKETS_80),
        "ticket_to_node": dict(sorted(TICKET_TO_NODE.items())), "node_dag": NODE_DAG, "node_ds_cases": NODE_DS_CASES,
        "v01_scripts": [{"id": i, "script": s, "args": list(a), "work_order": w} for i, s, a, w in V01_STATIC_SCRIPTS],
        "checks": checks,
        "counts": {
            "total_checks": len(checks), "rust_test_checks": rust_count, "gate_script_checks": len(checks) - rust_count,
            "operators_v1": len(OPERATORS_V1_64), "tickets": len(ALL_TICKETS_80),
            "per_node": {n: sum(1 for c in checks if c["designated_node"] == n) for n in ALL_NODES},
        },
    }
    manifest = {**body, "manifest_sha256": canonical_sha256(body)}
    if (errs := validate_manifest_structure(manifest, repo=repo)):
        raise RuntimeError(f"Generated manifest failed validation: {errs[:10]}")
    write_json(out_path, manifest)
    return manifest

def discover_manifest(repo: Path, manifest_path: Path, toolchain: str) -> dict[str, Any]:
    manifest = load_json_strict(manifest_path)
    errors = validate_manifest_structure(manifest, repo=repo)
    members, _, ident_to_pkg = load_workspace_members(repo)
    if len(members) != EXPECTED_WORKSPACE_MEMBERS:
        errors.append(f"LIVE_WORKSPACE_MEMBER_MISMATCH:{len(members)}!={EXPECTED_WORKSPACE_MEMBERS}")
    checks: list[dict[str, Any]] = manifest.get("checks", [])
    rust_checks = [c for c in checks if c.get("kind") == "rust_test"]
    non_rust = [c for c in checks if c.get("kind") != "rust_test"]
    errors.extend(f"MISSING_GATE_SCRIPT:{c.get('check_id')}:{c.get('script')}" for c in non_rust if not isinstance(c.get("script"), str) or not (repo / c["script"]).is_file())
    listed, ignored = query_cargo_lists_for_packages(repo, sorted({c["package"] for c in rust_checks}), ident_to_pkg, toolchain)
    d_errs, disc_rust, ign_hits = verify_exact_discovery_counts(rust_checks, listed, ignored)
    errors.extend(d_errs)
    return {
        "profile": PROFILE_QUANT_V1, "manifest_sha256": manifest.get("manifest_sha256"), "status": "PASS" if not errors else "FAIL",
        "operators_v1_count": len(manifest.get("operators_v1", [])), "tickets_count": len(manifest.get("tickets", [])),
        "workspace_members": len(members), "whitelist_edges": manifest.get("actual_whitelist_edges"),
        "expected_rust_tests": len(rust_checks), "discovered_rust_tests": disc_rust, "gate_script_checks": len(non_rust),
        "total_checks": len(checks), "unique_match_all_eq_1": not errors, "ignored_count": ign_hits,
        "per_node": manifest.get("counts", {}).get("per_node", {}), "errors": errors,
    }

def audit_receipt(rec: dict[str, Any], expected_candidate_sha256: str | None = None) -> list[str]:
    """Strict anti-simulation, cross-SHA, host-path, discovery & quality auditor (Q46/Q64/Q80)."""
    errors: list[str] = []
    node, status = rec.get("node"), rec.get("status")
    if rec.get("schema") != RECEIPT_SCHEMA_V1:
        errors.append(f"INVALID_RECEIPT_SCHEMA:{rec.get('schema')}")
    if node not in ALL_NODES:
        errors.append(f"INVALID_RECEIPT_NODE:{node}")
    if status not in VALID_STATUSES:
        errors.append(f"INVALID_RECEIPT_STATUS:{status}")
    cand_sha = rec.get("candidate_sha256")
    if not isinstance(cand_sha, str) or not SHA256_HEX_RE.match(cand_sha) or cand_sha == "0" * 64:
        errors.append("INVALID_CANDIDATE_SHA256")
    elif expected_candidate_sha256 is not None and cand_sha != expected_candidate_sha256:
        errors.append(f"CROSS_SHA_RECEIPT_MIXING:{node}:{cand_sha[:12]}!={expected_candidate_sha256[:12]}")
    git_sha = rec.get("candidate_git_sha")
    if git_sha is not None and (not isinstance(git_sha, str) or not GIT_SHA40_RE.match(git_sha)):
        errors.append("INVALID_CANDIDATE_GIT_SHA")

    hw = rec.get("hardware") if isinstance(rec.get("hardware"), dict) else {}
    ev_level, ev_tier = rec.get("evidence_level"), rec.get("evidence_tier")
    if ev_level not in VALID_EVIDENCE_LEVELS:
        errors.append(f"INVALID_EVIDENCE_LEVEL:{node}:{ev_level}")
    sim_fields = (ev_level, ev_tier, rec.get("actual_backend"), hw.get("backend"), hw.get("device_name"), hw.get("arch_tag"), hw.get("target_id"))
    if (bool(hw.get("is_software_rasterizer")) or any(looks_simulated(f) for f in sim_fields)) and (
        status == "PASS" or ev_level == "hardware_measured" or ev_tier == "hardware_measured"
    ):
        errors.append(f"ANTI_SIMULATION_VIOLATION:{node}")
    if node in ("V04", "V08") and status == "PASS" and (
        ev_level != "hardware_measured" or hw.get("is_software_rasterizer") is not False or int(hw.get("queue_completions", 0)) < 1
    ):
        errors.append(f"HARDWARE_MEASURED_REQUIRED_FOR_PASS:{node}")
    if status == "BLOCKED" and (not isinstance(rec.get("blocked_reason"), str) or not rec["blocked_reason"].strip()):
        errors.append(f"BLOCKED_WITHOUT_REASON:{node}")
    disc = rec.get("discovery")
    if isinstance(disc, dict) and status == "PASS" and (
        disc.get("profile") != PROFILE_QUANT_V1 or disc.get("unique_match_all_eq_1") is not True
        or int(disc.get("discovered_cases", 0)) != int(disc.get("expected_cases", -1))
        or int(disc.get("expected_cases", 0)) < 1 or int(disc.get("ignored_count", 0)) > 0
    ):
        errors.append(f"DISCOVERY_INTEGRITY_FAILED:{node}")
    qm = rec.get("quality_metrics")
    if isinstance(qm, dict):
        for k, v in qm.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                errors.append(f"NON_FINITE_QUALITY_METRIC:{node}:{k}")
    if rec.get("release_scope") == "production" and status == "PASS":
        if ev_level != "hardware_measured" or hw.get("is_software_rasterizer") is not False or int(hw.get("queue_completions", 0)) < 1:
            errors.append(f"PRODUCTION_REQUIRES_HARDWARE_MEASURED:{node}")
        if isinstance(qm, dict):
            if any(qm.get(k) is not None and (not math.isfinite(float(qm[k])) or float(qm[k]) > lim) for k, lim in (("delta_nll_ci95_ub", PROD_GATE_MAX_DELTA_NLL_UB), ("delta_nll", PROD_GATE_MAX_DELTA_NLL_UB), ("acc_drop_ci95_ub_pp", 1.0), ("code_exec_drop_pp", PROD_GATE_MAX_CODE_EXEC_DROP_PP))):
                errors.append(f"PRODUCTION_QUALITY_GATE_EXCEEDED:{node}")
    if any(has_host_path(s) for s in (rec.get("receipt_id"), rec.get("model_family"), rec.get("blocked_reason"), hw.get("target_id"), hw.get("backend"), hw.get("arch_tag"), hw.get("device_name"))):
        errors.append(f"HOST_PATH_LEAK:{node}")
    for c in rec.get("cases") or []:
        if isinstance(c, dict):
            if has_host_path(c.get("case_id")) or has_host_path(c.get("failure_reason")):
                errors.append(f"HOST_PATH_LEAK:{node}:case"); break
            if c.get("status") == "PASS" and (looks_simulated(c.get("actual_backend")) or looks_simulated(c.get("evidence_tier"))):
                errors.append(f"ANTI_SIMULATION_VIOLATION:{node}:case"); break
            if status == "PASS" and c.get("status") != "PASS":
                errors.append(f"PASS_RECEIPT_CONTAINS_NON_PASS_CASE:{node}:{c.get('case_id')}:{c.get('status')}"); break
    return errors

def audit_receipt_set(receipts: list[dict[str, Any]], expected_candidate_sha256: str) -> list[str]:
    errors, seen = [], set()
    for rec in receipts:
        errors.extend(audit_receipt(rec, expected_candidate_sha256=expected_candidate_sha256))
        node = str(rec.get("node", ""))
        if node in seen:
            errors.append(f"DUPLICATE_NODE_RECEIPT:{node}")
        seen.add(node)
    return errors

def _execute_cargo_exact(
    repo: Path, packages: list[str], checks: list[dict[str, Any]], ident_to_pkg: dict[str, str],
    toolchain: str, extra_cargo_args: list[str], prefix: str = "",
) -> tuple[list[dict[str, Any]], str, int]:
    cmd = cargo_prefix(toolchain) + ["test", *[x for p in packages for x in ("-p", p)], "--lib", "--locked", *extra_cargo_args, "--", "--exact", *[c["fully_qualified_test_id"] for c in checks]]
    rc, merged, dt = run_cmd_merged(cmd, repo)
    passed_recs, failed_recs, ignored_recs, _ = parse_cargo_run_output(merged, ident_to_pkg, fallback_pkg=(packages[0] if len(packages) == 1 else None))
    per_ms, outcomes, pass_count = int((dt * 1000.0) / max(len(checks), 1)), [], 0
    for chk in checks:
        pkg, fqid = chk["package"], chk["fully_qualified_test_id"]
        rkey, cid = (pkg, "lib", fqid), bounded_case_id(f"{prefix}{pkg}::", fqid)
        if rkey in passed_recs and rkey not in failed_recs and rkey not in ignored_recs and (rc == 0 or bool(failed_recs)):
            st, reason, obs_rc = "PASS", None, 0; pass_count += 1
        elif rkey in ignored_recs:
            st, reason, obs_rc = "FAIL", "IGNORED_TEST_REJECTED", 1
        elif rkey in failed_recs:
            st, reason, obs_rc = "FAIL", f"TEST_FAILED:{pkg}::{fqid}", rc or 1
        else:
            st, reason, obs_rc = "FAIL", f"ZERO_MATCH_OR_CRASH:{pkg}::{fqid}:rc={rc}", rc or 1
        outcomes.append(_case_outcome(cid, chk["work_order"], chk.get("ds_case"), chk.get("acceptance_kind", "exact"), st, per_ms, 0, obs_rc, reason))
    return outcomes, f"$ {' '.join(cmd)}\n{merged}\n", pass_count

def _verify_contracts_dir(repo: Path) -> tuple[bool, str]:
    cdir = repo / "quant" / "contracts"
    schemas = sorted(cdir.glob("*.schema.json")) if cdir.is_dir() else []
    if not schemas:
        return False, "missing quant/contracts/*.schema.json"
    for sp in schemas:
        if not isinstance((doc := load_json_strict(sp)), dict) or "$schema" not in doc:
            return False, f"invalid schema {sp.name}"
    return True, f"validated {len(schemas)} schemas"

def _verify_capabilities_template(repo: Path) -> tuple[bool, dict[str, Any], str]:
    cpath = repo / "docs" / "CAPABILITIES.json"
    if not cpath.is_file():
        return False, {}, "missing docs/CAPABILITIES.json"
    doc = load_json_strict(cpath)
    gguf = [e for e in doc.get("entries", []) if e.get("operation") == "train_lora_or_sft_direct_on_gguf"]
    return (True, doc, "ok") if (gguf and all(e.get("verified_level") == "unsupported" for e in gguf)) else (False, doc, "GGUF direct training policy violated")

def ingest_verified_rocm_receipts(
    repo: Path, rocm_dir: Path | None, expected_candidate_sha256: str
) -> dict[str, Any] | None:
    """Ingests external `rocm-plan/v1` receipts (`V07..V11`) when all 5 pass live AMD GPU schema & anti-simulation gates."""
    env_dir = os.environ.get("TV_ROCM_RECEIPT_DIR", "").strip()
    rdir = rocm_dir if rocm_dir is not None else (Path(env_dir) if env_dir else None)
    if rdir is None:
        return None
    rdir = rdir if rdir.is_absolute() else (repo / rdir)
    if not rdir.is_dir():
        raise RuntimeError(f"ROCM_RECEIPT_DIR_NOT_FOUND:{sanitize_host_text(str(rdir))}")
    sdir = str(Path(__file__).resolve().parent)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    from rocm_verify_oracles import audit_rocm_receipt, load_rocm_schema

    r_schema = load_rocm_schema(repo)
    req_nodes = ("V07", "V08", "V09", "V10", "V11")
    recs: dict[str, dict[str, Any]] = {}
    for n in req_nodes:
        rp = rdir / f"{n}_receipt.json"
        if not rp.is_file():
            continue
        rec = load_json_strict(rp)
        if (errs := audit_rocm_receipt(rec, expected_candidate_sha256=expected_candidate_sha256, schema_doc=r_schema)):
            raise RuntimeError(f"ROCM_RECEIPT_AUDIT_FAILED:{n}:{errs}")
        recs[n] = rec
    if not all(n in recs and recs[n].get("status") == "PASS" for n in req_nodes):
        return None
    if not all(
        r.get("evidence_level") == "hardware_measured"
        and r.get("hardware", {}).get("backend") == "rocm"
        and r.get("hardware", {}).get("is_simulated") is False
        and r.get("hardware", {}).get("is_software_rasterizer") is False
        and int(r.get("hardware", {}).get("hip_event_completions", 0)) >= 1
        for r in recs.values()
    ):
        raise RuntimeError("ROCM_RECEIPT_MISSING_HARDWARE_MEASURED_INVARIANT")
    v09_hw = recs["V09"]["hardware"]
    return {
        "target": "rocm", "work_order": "Q30", "ds_case": "DS06", "status": "PASS",
        "evidence_level": "hardware_measured", "actual_backend": "rocm",
        "device_name": v09_hw["device_name"], "arch_tag": v09_hw["arch_tag"],
        "queue_completions": sum(int(r["hardware"]["hip_event_completions"]) for r in recs.values()),
        "backed_by_receipt_id": recs["V09"]["receipt_id"],
        "rocm_receipt_digests": {n: recs[n]["receipt_sha256"] for n in req_nodes},
        "blocked_reason": None,
    }

def verify_capabilities_backed_by_receipts(
    caps_doc: dict[str, Any],
    receipts_by_node: dict[str, dict[str, Any]],
    candidate_sha256: str,
    hw_targets: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Fail closed if any capability claims hardware_measured without a same-SHA verified hardware receipt (Q52)."""
    errors: list[str] = []
    if caps_doc.get("candidate_sha256") != candidate_sha256:
        errors.append("CAPABILITIES_CANDIDATE_SHA_MISMATCH")
    if not any(e.get("operation") == "train_lora_or_sft_direct_on_gguf" and e.get("verified_level") == "unsupported" for e in caps_doc.get("entries", [])):
        errors.append("GGUF_DIRECT_TRAINING_MUST_REMAIN_UNSUPPORTED")
    absent_set = {t[0] for t in ABSENT_HW_TARGET_META}
    for q in caps_doc.get("quant_v1_capabilities", []):
        if q.get("verified_level") != "hardware_measured":
            continue
        cid = str(q.get("capability_id", "unknown"))
        if q.get("target") == "rocm" and q.get("backed_by_node") == "rocm-plan/V07-V11":
            rt = (hw_targets or {}).get("rocm", {})
            digs = rt.get("rocm_receipt_digests")
            if not (
                rt.get("status") == "PASS" and rt.get("evidence_level") == "hardware_measured"
                and rt.get("actual_backend") == "rocm" and not looks_simulated(rt.get("device_name"))
                and int(rt.get("queue_completions", 0)) >= 5 and rt.get("backed_by_receipt_id") == q.get("backed_by_receipt_id")
                and isinstance(digs, dict) and set(digs) == {"V07", "V08", "V09", "V10", "V11"}
            ):
                errors.append(f"UNBACKED_OR_SPOOFED_ROCM_CAPABILITY:{cid}")
            continue
        rec = receipts_by_node.get(str(q.get("backed_by_node")))
        if rec is None:
            errors.append(f"UNBACKED_HARDWARE_CAPABILITY:{cid}"); continue
        hw = rec.get("hardware", {})
        if rec.get("candidate_sha256") != candidate_sha256:
            errors.append(f"CROSS_SHA_CAPABILITY_BACKING:{cid}")
        # Allow target-specific Apple Metal backing from a V04 receipt whose overall status is BLOCKED
        # solely due to absent non-Apple targets, provided apple_metal itself PASSed with live Metal queues.
        target_pass = (
            q.get("target") == "metal"
            and rec.get("node") == "V04"
            and rec.get("status") in ("PASS", "BLOCKED")
            and not any(c.get("status") == "FAIL" for c in (rec.get("cases") or []))
            and bool(hw_targets and hw_targets.get("apple_metal", {}).get("status") == "PASS"
                     and hw_targets.get("apple_metal", {}).get("evidence_level") == "hardware_measured"
                     and int(hw_targets.get("apple_metal", {}).get("queue_completions", 0)) >= 1)
        )
        if rec.get("receipt_id") != q.get("backed_by_receipt_id") or (rec.get("status") != "PASS" and not target_pass):
            errors.append(f"NON_PASS_CAPABILITY_BACKING:{cid}")
        if rec.get("evidence_level") != "hardware_measured" or hw.get("is_software_rasterizer") is True or int(hw.get("queue_completions", 0)) < 1:
            errors.append(f"NON_HW_OR_ZERO_QUEUE_CAPABILITY_BACKING:{cid}")
        if q.get("target") in absent_set and hw.get("backend") != q.get("target"):
            errors.append(f"ABSENT_TARGET_SPOOFED_AS_MEASURED:{cid}")
    return errors

def build_f12_index_and_capabilities(
    repo: Path, out_dir: Path, git_meta: dict[str, Any], manifest: dict[str, Any], hw_matrix: dict[str, Any] | None,
    rocm_receipt_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cand_sha = git_meta["candidate_sha256"]
    receipts_by_node = {n: load_json_strict(p) for n in ALL_NODES if (p := out_dir / f"{n}_receipt.json").is_file()}
    if (a_errs := audit_receipt_set(list(receipts_by_node.values()), expected_candidate_sha256=cand_sha)):
        raise RuntimeError(f"RECEIPT_AUDIT_FAILED:{a_errs}")

    mpath = out_dir / "V04_hardware_matrix.json"
    hw_targets = dict((hw_matrix if hw_matrix is not None else (load_json_strict(mpath) if mpath.is_file() else {"targets": probe_absent_hardware_targets()})).get("targets", {}))
    rocm_live = ingest_verified_rocm_receipts(repo, rocm_receipt_dir, cand_sha)
    if rocm_live is not None:
        hw_targets["rocm"] = rocm_live
    block_reasons = (["DIRTY_WORKING_TREE"] if git_meta["dirty_tree"] else [])
    if (missing := [n for n in ALL_NODES if receipts_by_node.get(n, {}).get("status") != "PASS"]):
        block_reasons.append(f"NODES_NOT_ALL_PASS:{','.join(missing)}")
    if hw_targets.get("ds41_full_510gb_snapshot", {}).get("status") != "PASS":
        block_reasons.append("FULL_510GB_DS41_SNAPSHOT_BLOCKED")
    release_authorized = not block_reasons

    node_summary = {
        n: {
            "receipt_id": r["receipt_id"], "status": r["status"], "evidence_level": r["evidence_level"],
            "cases_total": len(r.get("cases", [])), "cases_passed": sum(1 for c in r.get("cases", []) if c.get("status") == "PASS"),
            "cases_blocked": sum(1 for c in r.get("cases", []) if c.get("status") == "BLOCKED"),
            "backend": r["hardware"]["backend"], "device_name": r["hardware"]["device_name"],
        } for n, r in sorted(receipts_by_node.items())
    }
    v04_rec = receipts_by_node.get("V04")
    # Never fabricate a synthetic R4 1M-context research entry without a real measured DS4.1 eval receipt.
    research_entries: list[dict[str, Any]] = []

    f12_body = {
        "schema": F12_INDEX_SCHEMA_V1, "profile": PROFILE_QUANT_V1, "manifest_sha256": manifest.get("manifest_sha256"),
        "candidate_sha256": cand_sha, "candidate_git_sha": git_meta["candidate_git_sha"], "git_tree_sha": git_meta["git_tree_sha"],
        "dirty_tree": git_meta["dirty_tree"], "release_authorized": release_authorized, "release_block_reasons": block_reasons,
        "context_baseline_tokens": CONTEXT_BASELINE_TOKENS, "node_receipts": node_summary, "hardware_targets": hw_targets,
        "production_entries": [], "research_entries": research_entries, "rollback_anchors": [],
    }
    f12_index = {**f12_body, "index_sha256": canonical_sha256(f12_body)}

    ok_t, base_caps, msg_t = _verify_capabilities_template(repo)
    if not ok_t:
        raise RuntimeError(f"CAPABILITIES_TEMPLATE_INVALID:{msg_t}")
    v01_rec, m_info = receipts_by_node.get("V01"), hw_targets.get("apple_metal", {})
    metal_ok = bool(
        v04_rec
        and v04_rec["status"] in ("PASS", "BLOCKED")
        and not any(c.get("status") == "FAIL" for c in (v04_rec.get("cases") or []))
        and v04_rec["evidence_level"] == "hardware_measured"
        and v04_rec["hardware"]["backend"] == "metal"
        and int(v04_rec["hardware"]["queue_completions"]) >= 1
        and m_info.get("status") == "PASS"
        and m_info.get("evidence_level") == "hardware_measured"
        and int(m_info.get("queue_completions", 0)) >= 1
    )
    quant_caps: list[dict[str, Any]] = [
        {"capability_id": "quant_v1_static_gate", "target": "static", "verified_level": "static_only" if (v01_rec and v01_rec["status"] == "PASS") else "not_run", "backed_by_node": "V01" if v01_rec else None, "backed_by_receipt_id": v01_rec["receipt_id"] if v01_rec else None},
        {"capability_id": "quant_v1_apple_metal_live", "target": "metal", "device_name": v04_rec["hardware"]["device_name"] if metal_ok else None, "verified_level": "hardware_measured" if metal_ok else ("blocked" if m_info.get("status") == "BLOCKED" else "not_run"), "backed_by_node": "V04" if metal_ok else None, "backed_by_receipt_id": v04_rec["receipt_id"] if metal_ok else None, "blocked_reason": None if metal_ok else m_info.get("blocked_reason", "V04_NOT_RUN")},
        *[
            (
                {"capability_id": "quant_v1_rocm", "target": "rocm", "device_name": rocm_live["device_name"], "verified_level": "hardware_measured", "backed_by_node": "rocm-plan/V07-V11", "backed_by_receipt_id": rocm_live["backed_by_receipt_id"], "blocked_reason": None}
                if (t == "rocm" and rocm_live is not None)
                else {"capability_id": f"quant_v1_{t}", "target": t, "verified_level": "blocked", "backed_by_node": "V04" if v04_rec else None, "backed_by_receipt_id": v04_rec["receipt_id"] if v04_rec else None, "blocked_reason": hw_targets.get(t, {}).get("blocked_reason", dr)}
            )
            for t, _, _, dr in ABSENT_HW_TARGET_META
        ],
    ]
    for n, cid in (("V02", "quant_v1_cpu_codecs_d01_d10"), ("V03", "quant_v1_12_families_tvqpack_engram"), ("V05", "quant_v1_qat_qlora_tvckpt17_reload"), ("V06", "quant_v1_mckp_ldlq_ablations_ds10"), ("V07", "quant_v1_a_to_b_supernet_ds11"), ("V08", "quant_v1_cli_sdk_http_hotswap_ds12")):
        r = receipts_by_node.get(n)
        if r is None:
            v_lvl = "not_run"
        elif r["status"] == "PASS":
            v_lvl = r["evidence_level"]
        elif r["status"] == "BLOCKED":
            v_lvl = "unit_verified" if r.get("evidence_level") == "unit_verified" else "blocked"
        else:
            v_lvl = "not_run"
        quant_caps.append({"capability_id": cid, "target": r["hardware"]["backend"] if r else "cpu", "verified_level": v_lvl, "backed_by_node": n if r else None, "backed_by_receipt_id": r["receipt_id"] if r else None, "blocked_reason": r.get("blocked_reason") if r else None})

    caps_body = {
        "schema_version": CAPABILITIES_SCHEMA_V1, "profile": PROFILE_QUANT_V1, "candidate_sha256": cand_sha,
        "candidate_git_sha": git_meta["candidate_git_sha"], "dirty_tree": git_meta["dirty_tree"],
        "release_authorized": release_authorized, "release_block_reasons": block_reasons,
        "entries": base_caps.get("entries", []), "quant_v1_capabilities": quant_caps,
    }
    caps_doc = {**caps_body, "capabilities_sha256": canonical_sha256(caps_body)}
    if (c_errs := verify_capabilities_backed_by_receipts(caps_doc, receipts_by_node, cand_sha, hw_targets=hw_targets)):
        raise RuntimeError(f"CAPABILITIES_BACKING_AUDIT_FAILED:{c_errs}")
    write_json(out_dir / "f12_index.json", f12_index)
    write_json(out_dir / "CAPABILITIES.release.json", caps_doc)
    return f12_index, caps_doc

def verify_node(
    repo: Path, manifest: dict[str, Any], node: str, out_dir: Path,
    git_meta: dict[str, Any], ident_to_pkg: dict[str, str], toolchain: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    rpath, lpath = out_dir / f"{node}_receipt.json", out_dir / f"{node}.log"
    if rpath.exists() or lpath.exists():
        raise FileExistsError(f"IMMUTABLE_RECEIPT_EXISTS: refusing to overwrite {rpath}")
    for ex in sorted(out_dir.glob("V*_receipt.json")):
        if (prev_sha := load_json_strict(ex).get("candidate_sha256")) != git_meta["candidate_sha256"]:
            raise RuntimeError(f"CROSS_SHA_RECEIPT_MIXING:{ex.name}:{prev_sha}!={git_meta['candidate_sha256']}")

    rust_checks = [c for c in manifest["checks"] if c["designated_node"] == node and c["kind"] == "rust_test"]
    by_pkg: dict[str, list[dict[str, Any]]] = {}
    for chk in rust_checks:
        by_pkg.setdefault(chk["package"], []).append(chk)

    cases: list[dict[str, Any]] = []
    logs = [f"# quant/v1 node={node} sha={git_meta['candidate_sha256']} git={git_meta['candidate_git_sha']} dirty={git_meta['dirty_tree']}\n"]
    hw_matrix: dict[str, Any] | None = None
    mem_bytes, arch_tag = detect_host_memory_bytes(), f"{platform.system().lower()}-{platform.machine().lower()}"
    cpu_desc = f"Host CPU {platform.machine()} ({os.cpu_count() or 1} cores)"

    if node == "V01":
        for sid, srel, sargs, wo in V01_STATIC_SCRIPTS:
            argv = [sys.executable, srel, *sargs]
            rc, out, err, dt = run_cmd(argv, repo)
            logs.append(f"$ {' '.join(argv)}\n{out}\n{err}\n")
            cases.append(_case_outcome(sid, wo, "DS01", "exact", "PASS" if rc == 0 else "FAIL", int(dt * 1000), 0, rc, None if rc == 0 else sanitize_host_text((err or out).strip()[-240:])))
        ok_c, msg_c = _verify_contracts_dir(repo)
        cases.append(_case_outcome("v01_gate::quant_contracts_schemas", "Q46", "DS01", "exact", "PASS" if ok_c else "FAIL", 1, 0, 0 if ok_c else 1, None if ok_c else msg_c))
        st_errs = run_builtin_selftest_assertions(repo, run_disk_tests=False)
        cases.append(_case_outcome("v01_gate::q46_anti_simulation_selftest", "Q46", "DS01", "exact", "PASS" if not st_errs else "FAIL", 5, 0, 0 if not st_errs else 1, None if not st_errs else "; ".join(st_errs[:3])))

    total_rust_passed = 0
    disc_errs: list[str] = []
    disc_rust = 0
    ign_hits = 0
    if rust_checks:
        listed, ignored = query_cargo_lists_for_packages(repo, sorted(by_pkg), ident_to_pkg, toolchain)
        disc_errs, disc_rust, ign_hits = verify_exact_discovery_counts(rust_checks, listed, ignored)
        if disc_errs:
            for de in disc_errs:
                cases.append(_case_outcome(bounded_case_id(f"discover::{node}::", de), "Q46", NODE_DS_CASES[node][0], "exact", "FAIL", 0, 0, 1, sanitize_host_text(de)))
    for pkg in sorted(by_pkg):
        p_cases, p_log, n_ok = _execute_cargo_exact(repo, [pkg], by_pkg[pkg], ident_to_pkg, toolchain, ["--no-default-features"])
        cases.extend(p_cases); logs.append(p_log); total_rust_passed += n_ok

    if node == "V08":
        rc_ab, out_ab, err_ab, dt_ab = run_cmd([sys.executable, "artifacts/a_to_b_contracts/check_contracts.py"], repo)
        logs.append(f"$ {sys.executable} artifacts/a_to_b_contracts/check_contracts.py\n{out_ab}\n{err_ab}\n")
        ok_tm, _, msg_tm = _verify_capabilities_template(repo)
        cases.append(_case_outcome("v08_gate::q52_a_to_b_contracts_and_capabilities_policy", "Q52", "DS12", "exact", "PASS" if (rc_ab == 0 and ok_tm) else "FAIL", int(dt_ab * 1000), 0, 0 if (rc_ab == 0 and ok_tm) else 1, None if (rc_ab == 0 and ok_tm) else sanitize_host_text(msg_tm if not ok_tm else (err_ab or out_ab)[-240:])))
        q48_ok = not git_meta["dirty_tree"]
        cases.append(_case_outcome("v08_gate::q48_out_of_tree_and_candidate_sha_binding", "Q48", "DS12", "exact", "PASS" if q48_ok else "BLOCKED", 1, 0, 0 if q48_ok else None, None if q48_ok else "DIRTY_WORKING_TREE_BLOCKS_RELEASE_FREEZE"))

    blocked_reason: str | None = None
    if node == "V01":
        ev_level, status = "static_only", ("FAIL" if any(c["status"] == "FAIL" for c in cases) else "PASS")
        hw_obj = {"target_id": "static-gate-s0-quant", "backend": "static", "arch_tag": arch_tag, "device_name": cpu_desc, "queue_completions": 0, "is_software_rasterizer": False, "memory_ceiling_bytes": mem_bytes}
    elif node == "V04":
        metal_live, metal_name = probe_metal_device()
        absent = probe_absent_hardware_targets()
        targets_map: dict[str, Any] = {}
        metal_passed = 0
        if metal_live and metal_name:
            m_cases, m_log, metal_passed = _execute_cargo_exact(repo, ["tensvode-metal-kernels", "tensvode-metal-quant"], [c for c in rust_checks if c.get("metal_live_eligible")], ident_to_pkg, toolchain, ["--features", "metal"], prefix="metal_live::")
            cases.extend(m_cases); logs.append(m_log)
            m_ok = all(c["status"] == "PASS" for c in m_cases) and metal_passed > 0
            targets_map["apple_metal"] = {"target": "apple_metal", "work_order": "Q28", "ds_case": "DS06", "status": "PASS" if m_ok else "FAIL", "evidence_level": "hardware_measured", "actual_backend": "metal", "device_name": metal_name, "queue_completions": metal_passed, "blocked_reason": None}
        else:
            targets_map["apple_metal"] = {"target": "apple_metal", "work_order": "Q28", "ds_case": "DS06", "status": "BLOCKED", "evidence_level": "blocked", "actual_backend": "metal", "device_name": None, "queue_completions": 0, "blocked_reason": "NO_LIVE_APPLE_SILICON_METAL_DEVICE"}
        targets_map.update(absent)
        for tn, ti in sorted(absent.items()):
            cases.append(_case_outcome(f"hw_target::{tn}", ti["work_order"], ti["ds_case"], "fp", "BLOCKED", 0, None, None, ti["blocked_reason"]))
        hw_matrix = {"schema": "quant-v04-hardware-matrix/v1", "candidate_sha256": git_meta["candidate_sha256"], "targets": targets_map}
        ev_level = "hardware_measured" if (metal_live and metal_name and metal_passed > 0) else "unit_verified"
        blocked_targets = sorted(k for k, v in targets_map.items() if v.get("status") == "BLOCKED")
        if any(c["status"] == "FAIL" for c in cases):
            status = "FAIL"
        elif blocked_targets:
            status = "BLOCKED"
            blocked_reason = f"ABSENT_HARDWARE_TARGETS:{','.join(blocked_targets)}"
        elif metal_live and metal_name and metal_passed > 0:
            status = "PASS"
        else:
            status, blocked_reason = "BLOCKED", "NO_LIVE_GPU_HARDWARE_ON_HOST"
        hw_obj = {"target_id": "apple-silicon-metal" if (metal_live and metal_name) else "cpu-host-no-gpu", "backend": "metal" if (metal_live and metal_name) else "cpu", "arch_tag": arch_tag, "device_name": metal_name if (metal_live and metal_name) else cpu_desc, "queue_completions": metal_passed if (metal_live and metal_name) else 0, "is_software_rasterizer": False, "memory_ceiling_bytes": mem_bytes}
    elif node == "V08":
        ev_level = "unit_verified"
        if any(c["status"] == "FAIL" for c in cases):
            status = "FAIL"
        else:
            status = "BLOCKED"
            blocked_reason = "UNIT_VERIFIED_ONLY_LIVE_HARDWARE_SERVE_E2E_NOT_MEASURED"
        hw_obj = {"target_id": "host-cpu-v08", "backend": "cpu", "arch_tag": arch_tag, "device_name": cpu_desc, "queue_completions": 0, "is_software_rasterizer": False, "memory_ceiling_bytes": mem_bytes}
    else:
        ev_level = "unit_verified"
        status = "FAIL" if any(c["status"] == "FAIL" for c in cases) else "PASS"
        hw_obj = {"target_id": f"host-cpu-{node.lower()}", "backend": "cpu", "arch_tag": arch_tag, "device_name": cpu_desc, "queue_completions": 0, "is_software_rasterizer": False, "memory_ceiling_bytes": mem_bytes}

    exp_n = max(len(rust_checks) if rust_checks else len(cases), 1)
    disc_n = disc_rust if rust_checks else len(cases)
    unique_ok = (not disc_errs and disc_n == exp_n and ign_hits == 0) if rust_checks else (status == "PASS")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA_V1, "receipt_id": f"quant-v1-{node}-{git_meta['candidate_sha256'][:16]}",
        "candidate_sha256": git_meta["candidate_sha256"], "candidate_git_sha": git_meta["candidate_git_sha"],
        "node": node, "ds_cases": list(NODE_DS_CASES[node]), "ablation_cases": [f"E0{i}" for i in range(1, 8)] if node == "V06" else [],
        "status": status, "evidence_level": ev_level, "model_family": "F01-F12+DeepSeek-V4.1-Flash-1214",
        "profile": "R3", "release_scope": "static_gate" if node in ("V01", "V02", "V03", "V05", "V06", "V07") else "research",
        "package_root_digest": None, "binding_id": None, "plan_id": None, "hardware": hw_obj,
        "discovery": {"profile": PROFILE_QUANT_V1, "expected_cases": exp_n, "discovered_cases": disc_n, "unique_match_all_eq_1": unique_ok, "ignored_count": ign_hits},
        "cases": cases, "blocked_reason": blocked_reason, "generated_at_unix": int(time.time()),
    }
    if (a_errs := audit_receipt(receipt, expected_candidate_sha256=git_meta["candidate_sha256"])):
        raise RuntimeError(f"GENERATED_RECEIPT_AUDIT_FAILED:{node}:{a_errs}")
    out_dir.mkdir(parents=True, exist_ok=True)
    lpath.write_text(sanitize_host_text("".join(logs)), encoding="utf-8")
    write_json(rpath, receipt)
    if hw_matrix is not None:
        write_json(out_dir / "V04_hardware_matrix.json", hw_matrix)
    return receipt, hw_matrix

def run_builtin_selftest_assertions(repo: Path, run_disk_tests: bool = True) -> list[str]:
    """Built-in anti-spoofing, exact-discovery, cross-SHA, dirty-tree & absent-HW honesty tests."""
    failures: list[str] = []
    chk = lambda cond, msg: None if cond else failures.append(msg)

    chk(len(OPERATORS_V1_64) == 64 and len(set(OPERATORS_V1_64)) == 64 and all(o.endswith(".v1") for o in OPERATORS_V1_64), "ops_64")
    chk(len(ALL_TICKETS_80) == 80 and len(TICKET_TO_NODE) == 80 and EXPECTED_WORKSPACE_MEMBERS == 228 and MAX_WHITELIST_EDGES == 40, "constants")
    chk(CONTEXT_BASELINE_TOKENS == 1_048_576 and ops_id_rs_matches(repo), "ops_id_rs_sync")

    sha_a, sha_b = tvq1_domain_hash("candidate_v1", b"commit_a\ntree_a"), tvq1_domain_hash("candidate_v1", b"commit_b\ntree_b")
    base_rec: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA_V1, "receipt_id": "quant-v1-V04-selftest", "candidate_sha256": sha_a,
        "candidate_git_sha": "a" * 40, "node": "V04", "ds_cases": ["DS06"], "ablation_cases": [], "status": "PASS",
        "evidence_level": "hardware_measured", "model_family": "F12", "profile": "R3", "release_scope": "production",
        "hardware": {"target_id": "apple-silicon-metal", "backend": "metal", "arch_tag": "darwin-arm64", "device_name": "Apple M5 Max", "queue_completions": 14, "is_software_rasterizer": False, "memory_ceiling_bytes": 137_438_953_472},
        "discovery": {"profile": PROFILE_QUANT_V1, "expected_cases": 14, "discovered_cases": 14, "unique_match_all_eq_1": True, "ignored_count": 0},
        "cases": [], "blocked_reason": None, "generated_at_unix": 1_797_400_000,
    }
    chk(audit_receipt(base_rec, sha_a) == [], "valid_metal_pass_receipt")
    for tag, mut in (("ev_sim", {"evidence_level": "SIMULATED"}), ("tier_sim", {"evidence_tier": "SIMULATED"}), ("be_swift", {"actual_backend": "SwiftShader"}), ("be_llvm", {"actual_backend": "llvmpipe"}), ("be_mock", {"actual_backend": "mock_cuda"}), ("tier_stub", {"evidence_tier": "stub_backend"})):
        chk(any("ANTI_SIMULATION_VIOLATION" in e for e in audit_receipt({**base_rec, **mut}, sha_a)), f"reject_{tag}")
    chk(any("ANTI_SIMULATION_VIOLATION" in e for e in audit_receipt({**base_rec, "hardware": {**base_rec["hardware"], "is_software_rasterizer": True}}, sha_a)), "reject_sw_rast")
    chk(any("HARDWARE_MEASURED_REQUIRED_FOR_PASS" in e for e in audit_receipt({**base_rec, "hardware": {**base_rec["hardware"], "queue_completions": 0}}, sha_a)), "reject_zero_queue")

    s_chks = [{"package": "tensvode-quant-core", "fully_qualified_test_id": f"tests::t_q02_{p}"} for p in ("pos", "neg")]
    e_ok, n_ok, n_ig = verify_exact_discovery_counts(s_chks, {"tensvode-quant-core": ["tests::t_q02_pos", "tests::t_q02_neg"]}, {"tensvode-quant-core": []})
    chk(not e_ok and n_ok == 2 and n_ig == 0, "discovery_exact_1_pass")
    chk(any("ZERO_MATCH_DISCOVERY" in e for e in verify_exact_discovery_counts(s_chks, {"tensvode-quant-core": ["tests::t_q02_pos"]}, {})[0]), "discovery_0_match_fail")
    chk(any("AMBIGUOUS_MULTI_MATCH_DISCOVERY" in e for e in verify_exact_discovery_counts(s_chks, {"tensvode-quant-core": ["tests::t_q02_pos", "tests::t_q02_pos", "tests::t_q02_neg"]}, {})[0]), "discovery_gt1_fail")
    e_ig, _, ig_c = verify_exact_discovery_counts(s_chks, {"tensvode-quant-core": ["tests::t_q02_pos", "tests::t_q02_neg"]}, {"tensvode-quant-core": ["tests::t_q02_neg"]})
    chk(any("IGNORED_TEST_DISCOVERY" in e for e in e_ig) and ig_c == 1, "discovery_ignored_fail")

    rec_v01_a = {**base_rec, "node": "V01", "evidence_level": "static_only", "receipt_id": "r-v01-a"}
    rec_v02_b = {**base_rec, "node": "V02", "candidate_sha256": sha_b, "receipt_id": "r-v02-b"}
    chk(any("CROSS_SHA_RECEIPT_MIXING" in e for e in audit_receipt_set([rec_v01_a, rec_v02_b], sha_a)), "cross_sha_mix_fail")

    blk_cuda = {**base_rec, "receipt_id": "quant-v1-V04-cuda-blocked", "status": "BLOCKED", "hardware": {**base_rec["hardware"], "backend": "cuda", "device_name": "none", "queue_completions": 0}, "blocked_reason": "NO_LIVE_CUDA_GPU_DETECTED"}
    chk(audit_receipt(blk_cuda, sha_a) == [], "blocked_absent_hw_honest")
    chk(any("BLOCKED_WITHOUT_REASON" in e for e in audit_receipt({**blk_cuda, "blocked_reason": ""}, sha_a)), "blocked_empty_reason_fail")
    spoof_caps = {"candidate_sha256": sha_a, "entries": [{"operation": "train_lora_or_sft_direct_on_gguf", "verified_level": "unsupported"}], "quant_v1_capabilities": [{"capability_id": "quant_v1_cuda", "target": "cuda", "verified_level": "hardware_measured", "backed_by_node": "V04", "backed_by_receipt_id": base_rec["receipt_id"]}]}
    chk(any("ABSENT_TARGET_SPOOFED_AS_MEASURED" in e for e in verify_capabilities_backed_by_receipts(spoof_caps, {"V04": base_rec}, sha_a)), "unbacked_cuda_cap_fail")
    chk(any("HOST_PATH_LEAK" in e for e in audit_receipt({**blk_cuda, "blocked_reason": "err /Users/dev/secret"}, sha_a)), "host_path_leak_fail")
    chk(any("PRODUCTION_QUALITY_GATE_EXCEEDED" in e for e in audit_receipt({**base_rec, "quality_metrics": {"delta_nll_ci95_ub": 0.045, "code_exec_drop_pp": 0.5}}, sha_a)), "prod_nll_gate_fail")
    spoof_log = "     Running unittests src/lib.rs (target/debug/build/tensvode-quant-core/0123456789abcdef/out/tensvode_quant_core-0123456789abcdef)\nrunning 1 test\ntest tests::t_q02_pos ... ok\n\nsuccesses:\n---- tests::t_q02_pos stdout ----\ntest tests::t_q02_neg ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
    chk(parse_cargo_run_output(spoof_log, {"tensvode_quant_core": "tensvode-quant-core"})[0] == {("tensvode-quant-core", "lib", "tests::t_q02_pos")}, "cargo_spoof_immunity")

    if run_disk_tests:
        try:
            enforce_out_of_tree_path(repo, repo / "docs" / "illegal_receipts", False)
            chk(False, "in_tree_docs_must_reject")
        except ValueError as exc:
            chk("OUT_OF_TREE_RECEIPT_VIOLATION" in str(exc), "in_tree_docs_err")
        enforce_out_of_tree_path(repo, repo / "docs" / "scratch_ok", True)
        enforce_out_of_tree_path(repo, repo / "release" / sha_a, False)
        hw_t = probe_absent_hardware_targets()
        chk(set(hw_t) == {t[0] for t in ABSENT_HW_TARGET_META} and all(v["status"] == "BLOCKED" and v["blocked_reason"] for v in hw_t.values()), "absent_hw_blocked_honest")
        with tempfile.TemporaryDirectory(prefix="tv_quant_st_") as tmp:
            td = Path(tmp)
            enforce_out_of_tree_path(repo, td, False)
            write_json(td / "V04_receipt.json", base_rec)
            gm_dirty = {"candidate_sha256": sha_a, "candidate_git_sha": "a" * 40, "git_tree_sha": "b" * 40, "dirty_tree": True}
            f12_d, caps_d = build_f12_index_and_capabilities(repo, td, gm_dirty, {"manifest_sha256": "c" * 64}, {"targets": hw_t})
            chk(f12_d["release_authorized"] is False and "DIRTY_WORKING_TREE" in f12_d["release_block_reasons"], "dirty_tree_blocks_release")
            chk(f12_d["hardware_targets"]["rocm"]["status"] == "BLOCKED" and any(q["capability_id"] == "quant_v1_rocm" and q["verified_level"] == "blocked" for q in caps_d["quant_v1_capabilities"]), "rocm_blocked_without_receipts")
            from rocm_verify_oracles import seal_rocm_receipt
            rdir = td / "rocm_live"
            for rn in ("V07", "V08", "V09", "V10", "V11"):
                write_json(rdir / f"{rn}_receipt.json", seal_rocm_receipt({
                    "schema": "tv.rocm-verify-receipt/v1", "namespace": "rocm-plan/v1", "receipt_id": f"rocm-{rn}-st",
                    "node": rn, "qualified_node": f"rocm-plan/{rn}", "status": "PASS", "evidence_level": "hardware_measured",
                    "candidate_git_sha": "a" * 40, "git_tree_sha": "b" * 40, "candidate_sha256": sha_a, "dirty_tree": False,
                    "context_capability_tokens": 1048576, "executed_context_tokens": 4096 if rn in ("V10", "V11") else 0,
                    "hardware": {"target_id": "amd-rocm-gfx942-ord0", "backend": "rocm", "arch_tag": "gfx942", "device_name": "AMD Instinct MI300X", "driver_version": "60342131", "runtime_version": "60342131", "hiprtc_version": "6.3", "wavefront_size": 64, "total_memory_bytes": 192 * (1024**3), "free_memory_bytes": 180 * (1024**3), "hip_event_completions": 4, "is_simulated": False, "is_software_rasterizer": False},
                    "execution_telemetry": {"requested_mode": "resident", "actual_mode": "resident", "windows_evaluated": 1, "windows_on_gpu": 1, "windows_on_cpu": 0} if rn == "V11" else None,
                    "cases": [{"case_id": f"{rn}::ok", "polarity": "pos", "status": "PASS", "elapsed_ms": 1}],
                    "blocked_reason": None, "generated_at_unix": 1798000000,
                }))
            f12_r, caps_r = build_f12_index_and_capabilities(repo, td, gm_dirty, {"manifest_sha256": "c" * 64}, {"targets": hw_t}, rocm_receipt_dir=rdir)
            chk(f12_r["hardware_targets"]["rocm"]["status"] == "PASS" and any(q["capability_id"] == "quant_v1_rocm" and q["verified_level"] == "hardware_measured" for q in caps_r["quant_v1_capabilities"]), "rocm_upgraded_with_verified_v07_v11")
            write_json(td / "V02_receipt.json", rec_v02_b)
            try:
                build_f12_index_and_capabilities(repo, td, gm_dirty, {"manifest_sha256": "c" * 64}, {"targets": hw_t})
                chk(False, "disk_cross_sha_must_fail")
            except RuntimeError as exc:
                chk("CROSS_SHA_RECEIPT_MIXING" in str(exc), "disk_cross_sha_err")
    return failures

def run_self_test(repo: Path) -> int:
    failures = run_builtin_selftest_assertions(repo, run_disk_tests=True)
    print(json.dumps({
        "self_test": "PASS" if not failures else "FAIL", "profile": PROFILE_QUANT_V1,
        "operators_v1_count": len(OPERATORS_V1_64), "tickets_count": len(ALL_TICKETS_80),
        "expected_workspace_members": EXPECTED_WORKSPACE_MEMBERS, "max_whitelist_edges": MAX_WHITELIST_EDGES,
        "context_baseline_tokens": CONTEXT_BASELINE_TOKENS,
        "verified_invariants": [
            "ops_v1_64_registry_sync", "anti_simulation_simulated_swiftshader_llvmpipe_mock_stub_rejected",
            "discovery_zero_match_gt1_match_ignored_fail_closed", "cross_sha_receipt_mixing_rejected",
            "blocked_absent_hardware_honesty_and_unbacked_capability_rejected", "out_of_tree_receipt_enforcement",
            "dirty_tree_blocks_release_authorization", "cargo_3state_stdout_spoof_immunity",
            "host_path_privacy_and_production_quality_gate",
        ],
        "failures": failures,
    }, indent=2, sort_keys=True))
    return 0 if not failures else 1

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tensvode quant/v1 verification runner (Q46/Q48/Q52/Q64/Q80).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--toolchain", type=str, default=DEFAULT_TOOLCHAIN)
    sub = ap.add_subparsers(dest="command")
    for name, reqs in (
        ("generate-manifest", [("--out", {"type": Path, "required": True})]),
        ("discover", [("--manifest", {"type": Path, "required": True})]),
        ("verify", [("--manifest", {"type": Path, "required": True}), ("--node", {"choices": [*ALL_NODES, "ALL"], "required": True}), ("--out", {"type": Path, "required": True}), ("--rocm-receipt-dir", {"type": Path, "default": None}), ("--allow-in-tree-scratch", {"action": "store_true"})]),
        ("aggregate", [("--manifest", {"type": Path, "required": True}), ("--out", {"type": Path, "required": True}), ("--rocm-receipt-dir", {"type": Path, "default": None}), ("--allow-in-tree-scratch", {"action": "store_true"})]),
    ):
        sp = sub.add_parser(name)
        sp.add_argument("--profile", type=str, default=PROFILE_QUANT_V1)
        sp.add_argument("--repo", type=Path, default=None)
        sp.add_argument("--toolchain", type=str, default=None)
        for flag, kw in reqs:
            sp.add_argument(flag, **kw)
    return ap

def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    repo = (getattr(args, "repo", None) or Path(".")).resolve()
    toolchain = DEFAULT_TOOLCHAIN if getattr(args, "toolchain", None) is None else args.toolchain
    if args.self_test:
        return run_self_test(repo)
    if args.command not in ("generate-manifest", "discover", "verify", "aggregate"):
        ap.print_help(); return 2
    if args.profile != PROFILE_QUANT_V1:
        print(f"ERROR: unsupported profile `{args.profile}` (expected `{PROFILE_QUANT_V1}`)", file=sys.stderr)
        return 2
    if args.command == "generate-manifest":
        man = generate_manifest(repo, args.out if args.out.is_absolute() else (repo / args.out), toolchain)
        print(json.dumps({"action": "generate-manifest", "status": "PASS", "out": str(args.out), "manifest_sha256": man["manifest_sha256"], "counts": man["counts"]}, indent=2, sort_keys=True))
        return 0
    mpath = args.manifest if args.manifest.is_absolute() else (repo / args.manifest)
    if args.command == "discover":
        summary = discover_manifest(repo, mpath, toolchain)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["status"] == "PASS" else 1
    manifest = load_json_strict(mpath)
    if (m_errs := validate_manifest_structure(manifest, repo=repo)):
        print(json.dumps({"status": "FAIL", "errors": m_errs}, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    out_dir = args.out if args.out.is_absolute() else (repo / args.out)
    try:
        enforce_out_of_tree_path(repo, out_dir, allow_in_tree_scratch=bool(args.allow_in_tree_scratch))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 2
    gmeta = git_info(repo)
    if gmeta["dirty_tree"]:
        print("WARNING: working tree is dirty (dirty_tree=true); production release authorization is BLOCKED.", file=sys.stderr)
    if args.command == "aggregate":
        f12_idx, caps_doc = build_f12_index_and_capabilities(repo, out_dir, gmeta, manifest, None, rocm_receipt_dir=args.rocm_receipt_dir)
        print(json.dumps({"action": "aggregate", "profile": PROFILE_QUANT_V1, "candidate_sha256": gmeta["candidate_sha256"], "rocm_status": f12_idx["hardware_targets"].get("rocm", {}).get("status"), "release_authorized": f12_idx["release_authorized"], "f12_index_sha256": f12_idx["index_sha256"], "capabilities_sha256": caps_doc["capabilities_sha256"]}, indent=2, sort_keys=True))
        return 0
    _, _, ident_to_pkg = load_workspace_members(repo)
    receipts, hw_mat_last = [], None
    for node in (list(ALL_NODES) if args.node == "ALL" else [args.node]):
        rec, hw_mat = verify_node(repo, manifest, node, out_dir, gmeta, ident_to_pkg, toolchain)
        receipts.append(rec)
        if hw_mat is not None:
            hw_mat_last = hw_mat
    f12_idx, caps_doc = build_f12_index_and_capabilities(repo, out_dir, gmeta, manifest, hw_mat_last, rocm_receipt_dir=args.rocm_receipt_dir)
    print(json.dumps({
        "action": "verify", "profile": PROFILE_QUANT_V1, "candidate_sha256": gmeta["candidate_sha256"],
        "candidate_git_sha": gmeta["candidate_git_sha"], "dirty_tree": gmeta["dirty_tree"],
        "release_authorized": f12_idx["release_authorized"], "release_block_reasons": f12_idx["release_block_reasons"],
        "nodes": {r["node"]: {"status": r["status"], "evidence_level": r["evidence_level"], "cases": len(r["cases"])} for r in receipts},
        "f12_index_sha256": f12_idx["index_sha256"], "capabilities_sha256": caps_doc["capabilities_sha256"],
    }, indent=2, sort_keys=True))
    return 0 if all(r["status"] in ("PASS", "BLOCKED") for r in receipts) else 1

if __name__ == "__main__":
    raise SystemExit(main())
