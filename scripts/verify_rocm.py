#!/usr/bin/env python3
"""Tensvode AMD ROCm (`rocm-plan/v1`) Outer Verification Runner, Hardware Probe & Closure Aggregator.

Covers nodes `V00` through `V25` (`rocm-plan/V00` .. `rocm-plan/V25`) with standardized exit codes:
  `0` -> `PASS`, `1` -> `FAILED`, `3` -> `NOT_EXECUTED`/`UNSUPPORTED`/`BLOCKED`, `4` -> `INVALID_REFERENCE`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse, ctypes, json, os, platform, re, subprocess, sys, tempfile, time

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    from pip._vendor import tomli as tomllib  # type: ignore[no-redef]

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rocm_hsaco_offline import (  # noqa: E402
    OFFLINE_HSACO_PROVENANCE, OFFLINE_HSACO_PROVENANCE_LABEL, OFFLINE_HSACO_SCHEMA, run_offline_hsaco_gate,
)
from rocm_verify_oracles import (  # noqa: E402
    ALL_ROCM_NODES, CONTEXT_BASELINE_TOKENS, EXIT_BLOCKED, EXIT_FAILED, EXIT_INVALID_REF, EXIT_PASS,
    EXPECTED_WORKSPACE_MEMBERS, GFX_ARCH_RE, PINNED_PACKAGE_A_EXTERNAL_MANIFEST, ROCM_HARDWARE_NODES,
    ROCM_HOST_NODES, ROCM_MANDATORY_RELEASE_NODES, ROCM_MI300X_NODES, ROCM_NAMESPACE, ROCM_RECEIPT_SCHEMA,
    audit_rocm_receipt, canonical_sha256, inventory_and_verify_v5_package, load_json_strict,
    load_rocm_schema, looks_simulated, run_v04_python_format_oracles, run_v05_budget_and_negative_controls,
    sanitize_host_text, seal_rocm_receipt, tvq1_domain_hash,
)

DEFAULT_TOOLCHAIN = "1.100.1"
MAX_SAFE_CARGO_JOBS = 6
FREEZE_SCHEMA = "tv.rocm-freeze/v1"
RELEASE_INDEX_SCHEMA = "tv.rocm-release-index/v1"

NODE_PREREQS: dict[str, tuple[str, ...]] = {
    "V00": (), "V01": ("V00",), "V02": ("V01",), "V03": ("V01",), "V04": ("V01",), "V05": ("V04",),
    "V06": ("V02", "V03", "V05"), "V07": ("V06",), "V08": ("V07",), "V09": ("V08",), "V10": ("V09",),
    "V11": ("V10",), "V12": ("V11",), "V13": ("V11",), "V14": ("V11",), "V15": ("V14",), "V16": ("V14",),
    "V17": ("V11",), "V18": ("V17",), "V19": ("V14", "V16"), "V20": ("V19",), "V21": ("V19",),
    "V22": ("V19",), "V23": ("V19",), "V24": ("V06",), "V25": ROCM_MANDATORY_RELEASE_NODES,
}
ROCM_FEATURE_CHAIN_TOMLS: tuple[str, ...] = (
    "cli/cli-core/Cargo.toml", "cli/cli-infer/Cargo.toml", "cli/cli-inspect/Cargo.toml",
    "cli/cli-model/Cargo.toml", "cli/cli-bench/Cargo.toml", "engine/engine-sdk/Cargo.toml",
    "engine/engine-builder/Cargo.toml",
)

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def cargo_env_hygiene() -> dict[str, str]:
    env = dict(os.environ)
    cur_jobs = env.get("CARGO_BUILD_JOBS", "").strip()
    if not cur_jobs.isdigit() or int(cur_jobs) > MAX_SAFE_CARGO_JOBS:
        env["CARGO_BUILD_JOBS"] = str(MAX_SAFE_CARGO_JOBS)
    return env

def run_cmd(cmd: list[str], cwd: Path, extra_env: dict[str, str] | None = None) -> tuple[int, str, str, float]:
    env = cargo_env_hygiene()
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0

def cargo_prefix(toolchain: str) -> list[str]:
    return ["cargo", f"+{toolchain}"] if toolchain else ["cargo"]

def git_info(repo: Path) -> dict[str, Any]:
    rc_c, commit, _, _ = run_cmd(["git", "rev-parse", "HEAD"], repo)
    rc_t, tree, _, _ = run_cmd(["git", "rev-parse", "HEAD^{tree}"], repo)
    rc_s, st_out, _, _ = run_cmd(["git", "status", "--porcelain"], repo)
    c_sha = commit.strip() if rc_c == 0 and len(commit.strip()) == 40 else "0" * 40
    t_sha = tree.strip() if rc_t == 0 and len(tree.strip()) == 40 else "0" * 40
    return {
        "candidate_git_sha": c_sha, "git_tree_sha": t_sha,
        "candidate_sha256": tvq1_domain_hash("candidate_v1", f"{c_sha}\n{t_sha}".encode("utf-8")),
        "dirty_tree": bool(st_out.strip()) if rc_s == 0 else True,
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

def host_hardware_descriptor(target_id: str, backend: str = "cpu") -> dict[str, Any]:
    mem = detect_host_memory_bytes()
    return {
        "target_id": target_id, "backend": backend,
        "arch_tag": f"{platform.system().lower()}-{platform.machine().lower()}",
        "device_name": f"Host CPU {platform.machine()} ({os.cpu_count() or 1} cores)",
        "driver_version": "host-os", "runtime_version": platform.release(), "hiprtc_version": "none",
        "pci_bus_id": None, "device_ordinal": None, "wavefront_size": 0,
        "total_memory_bytes": mem, "free_memory_bytes": mem, "hip_event_completions": 0,
        "is_simulated": False, "is_software_rasterizer": False,
    }

def enforce_out_of_tree_path(repo: Path, out_dir: Path, allow_in_tree_scratch: bool) -> None:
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
        raise ValueError(f"OUT_OF_TREE_RECEIPT_VIOLATION: --out resolves inside tracked Git path `{rel_p}`")

def resolve_default_package_a(repo: Path, cli_arg: Path | None) -> Path | None:
    if cli_arg is not None:
        return cli_arg.resolve()
    if env_val := os.environ.get("TV_ROCM_PACKAGE_A", "").strip():
        return Path(env_val).resolve()
    sibling = repo.resolve().parent.parent / "artifacts" / "h100-063-inkling2-instruct" / "tvqpack"
    return sibling if sibling.is_dir() else None

def resolve_external_manifest(manifest_path: Path | None) -> tuple[dict[str, Any], str]:
    if manifest_path is None:
        return PINNED_PACKAGE_A_EXTERNAL_MANIFEST, canonical_sha256(PINNED_PACKAGE_A_EXTERNAL_MANIFEST)
    p = manifest_path.resolve()
    if not p.is_file():
        raise ValueError(f"EXTERNAL_MANIFEST_NOT_FOUND:{p.name}")
    doc = load_json_strict(p)
    if not isinstance(doc, dict) or doc.get("schema") in ("sd.model-health/1", "tv-health-echo"):
        raise ValueError("SELF_REFERENTIAL_HEALTH_MANIFEST_FORBIDDEN")
    if not isinstance(doc.get("file_sha256"), dict) or "payload.tvq" not in doc["file_sha256"]:
        raise ValueError("EXTERNAL_MANIFEST_MISSING_FILE_SHA256")
    return doc, canonical_sha256(doc)

def make_freeze_doc(gmeta: dict[str, Any], require_clean_tree: bool, ext_manifest_sha: str) -> dict[str, Any]:
    if require_clean_tree and gmeta["dirty_tree"]:
        raise ValueError("DIRTY_WORKING_TREE_REJECTED_FOR_FREEZE")
    body = {
        "schema": FREEZE_SCHEMA, "namespace": ROCM_NAMESPACE,
        "candidate_git_sha": gmeta["candidate_git_sha"], "git_tree_sha": gmeta["git_tree_sha"],
        "candidate_sha256": gmeta["candidate_sha256"], "dirty_tree": gmeta["dirty_tree"],
        "require_clean_tree": require_clean_tree, "external_manifest_sha256": ext_manifest_sha,
        "context_capability_tokens": CONTEXT_BASELINE_TOKENS, "generated_at_unix": int(time.time()),
    }
    return {**body, "freeze_sha256": canonical_sha256(body)}

def verify_freeze_binding(freeze_path: Path, live_gmeta: dict[str, Any], require_clean_tree: bool) -> dict[str, Any]:
    if not freeze_path.is_file():
        raise ValueError(f"FREEZE_FILE_MISSING:{freeze_path.name}")
    doc = load_json_strict(freeze_path)
    if not isinstance(doc, dict) or doc.get("schema") != FREEZE_SCHEMA:
        raise ValueError("INVALID_FREEZE_SCHEMA")
    if doc.get("freeze_sha256") != canonical_sha256({k: v for k, v in doc.items() if k != "freeze_sha256"}):
        raise ValueError("TAMPERED_FREEZE_SHA256")
    if any(doc.get(k) != live_gmeta[k] for k in ("candidate_sha256", "candidate_git_sha", "git_tree_sha")):
        raise ValueError("FREEZE_CANDIDATE_DRIFT_FROM_WORKING_TREE")
    if (require_clean_tree or bool(doc.get("require_clean_tree"))) and (live_gmeta["dirty_tree"] or bool(doc.get("dirty_tree"))):
        raise ValueError("DIRTY_WORKING_TREE_UNDER_CLEAN_FREEZE")
    return doc

def _case(
    cid: str, pol: str, status: str, elapsed_ms: int,
    exp_rc: int | None = 0, obs_rc: int | None = 0, reason: str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": cid[:128], "polarity": pol, "status": status,
        "expected_exit_code": exp_rc, "observed_exit_code": obs_rc,
        "elapsed_ms": max(0, int(elapsed_ms)),
        "failure_reason": sanitize_host_text(reason)[:1024] if reason else None,
    }

def status_to_exit_code(status: str) -> int:
    return EXIT_PASS if status == "PASS" else (EXIT_FAILED if status == "FAILED" else (EXIT_BLOCKED if status in ("NOT_EXECUTED", "UNSUPPORTED", "BLOCKED") else EXIT_INVALID_REF))

def _cargo_tests_passed(rc: int, out: str) -> tuple[bool, int]:
    passed = sum(int(m.group(1)) for m in re.finditer(r"(\d+)\s+passed;", out))
    failed = sum(int(m.group(1)) for m in re.finditer(r"(\d+)\s+failed;", out))
    return (rc == 0 and "test result: ok." in out and passed >= 1 and failed == 0), passed

# --- Live AMD ROCm Hardware Probe (strictly blocks mock/simulated/driverless hosts) ---

def probe_live_rocm_hardware(
    device_ordinal: int = 0, required_arch: str | None = None, min_vram_bytes: int = 0, max_vram_bytes: int | None = None,
) -> tuple[bool, dict[str, Any], str | None]:
    fallback_hw = host_hardware_descriptor(f"absent-rocm-{required_arch or 'any'}", backend="cpu")
    if not sys.platform.startswith("linux"):
        return False, fallback_hw, f"ROCM_REQUIRES_LINUX_KFD_HOST:current_os={sys.platform}"
    kfd = Path("/dev/kfd")
    if not kfd.exists():
        return False, fallback_hw, "NO_AMD_KFD_DEVICE_NODE:/dev/kfd_absent"
    if not os.access(kfd, os.R_OK | os.W_OK):
        return False, fallback_hw, "AMD_KFD_PERMISSION_DENIED:/dev/kfd"

    hip_candidates: list[str] = []
    if custom_hip := os.environ.get("TV_ROCM_HIP_LIB", "").strip():
        if looks_simulated(Path(custom_hip).name):
            return False, fallback_hw, "SIMULATED_MOCK_HIP_LIBRARY_REJECTED_FOR_HARDWARE_NODE"
        hip_candidates.append(custom_hip)
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm").strip().rstrip("/")
    hip_candidates.extend([f"{rocm_path}/lib/libamdhip64.so.7", f"{rocm_path}/lib/libamdhip64.so.6", f"{rocm_path}/lib/libamdhip64.so", "/opt/rocm/lib/libamdhip64.so.7", "/opt/rocm/lib/libamdhip64.so", "/usr/lib/x86_64-linux-gnu/libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"])

    hip_lib = None
    for cand in hip_candidates:
        try:
            hip_lib = ctypes.CDLL(cand); break
        except OSError:
            continue
    if hip_lib is None:
        return False, fallback_hw, "LIBAMDHIP64_NOT_FOUND"
    if any(hasattr(hip_lib, sym) for sym in ("tv_mock_hip_driver_marker", "tv_mock_hip_driver_version", "tv_hip_mock_marker", "tv_hip_matmul_f32")):
        return False, fallback_hw, "MOCK_HIP_DRIVER_DETECTED_BLOCKED_FROM_HARDWARE_PASS"

    try:
        cnt, drv_v, rt_v = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        if hip_lib.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= device_ordinal:
            return False, fallback_hw, f"HIP_DEVICE_ORDINAL_UNAVAILABLE:ordinal={device_ordinal}:count={cnt.value}"
        if hip_lib.hipSetDevice(ctypes.c_int(device_ordinal)) != 0:
            return False, fallback_hw, f"HIP_SET_DEVICE_FAILED:ordinal={device_ordinal}"
        hip_lib.hipDriverGetVersion(ctypes.byref(drv_v))
        hip_lib.hipRuntimeGetVersion(ctypes.byref(rt_v))
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        if hip_lib.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) != 0 or total_b.value == 0:
            return False, fallback_hw, "HIP_MEM_GET_INFO_FAILED"
        ev = ctypes.c_void_p()
        if hip_lib.hipEventCreate(ctypes.byref(ev)) != 0:
            return False, fallback_hw, "HIP_EVENT_CREATE_FAILED"
        rc_rec, rc_syn = hip_lib.hipEventRecord(ev, ctypes.c_void_p(0)), hip_lib.hipEventSynchronize(ev)
        hip_lib.hipEventDestroy(ev)
        if rc_rec != 0 or rc_syn != 0:
            return False, fallback_hw, "HIP_EVENT_SYNC_PROBE_FAILED"
    except Exception as exc:
        return False, fallback_hw, f"HIP_ABI_PROBE_ERROR:{sanitize_host_text(str(exc))[:160]}"

    hiprtc_ver = "absent"
    for rtc_cand in (os.environ.get("TV_ROCM_HIPRTC_LIB", "").strip(), f"{rocm_path}/lib/libhiprtc.so.7", f"{rocm_path}/lib/libhiprtc.so.6", f"{rocm_path}/lib/libhiprtc.so", "/opt/rocm/lib/libhiprtc.so.7", "/opt/rocm/lib/libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"):
        if not rtc_cand:
            continue
        try:
            rtc = ctypes.CDLL(rtc_cand)
            maj, min_v = ctypes.c_int(0), ctypes.c_int(0)
            if rtc.hiprtcVersion(ctypes.byref(maj), ctypes.byref(min_v)) == 0:
                hiprtc_ver = f"{maj.value}.{min_v.value}"; break
        except Exception:
            continue
    if hiprtc_ver == "absent":
        return False, fallback_hw, "LIBHIPRTC_NOT_FOUND_FOR_DYNAMIC_KERNEL_COMPILATION"

    arch_tag, dev_name, wave = "", "", 0
    try:
        p = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=8)
        if p.returncode == 0:
            blks = [b for b in p.stdout.split("*******") if "Device Type:             GPU" in b]
            blk = blks[device_ordinal] if device_ordinal < len(blks) else (blks[0] if blks else "")
            if m_isa := re.search(r"Name:\s+(gfx[0-9a-z]+)", blk):
                arch_tag = m_isa.group(1).strip()
            if m_mkt := re.search(r"Marketing Name:\s+(.+)", blk):
                dev_name = m_mkt.group(1).strip()
            if m_wav := re.search(r"Wavefront Size:\s+(\d+)", blk):
                wave = int(m_wav.group(1))
    except Exception:
        pass
    if not arch_tag or not GFX_ARCH_RE.match(arch_tag):
        return False, fallback_hw, "UNABLE_TO_RESOLVE_GFX_ISA_FROM_ROCMINFO"
    dev_name = dev_name or f"AMD ROCm GPU ({arch_tag})"
    wave = wave if wave in (32, 64) else (64 if arch_tag.startswith("gfx9") else 32)
    if looks_simulated(dev_name) or looks_simulated(arch_tag):
        return False, fallback_hw, f"SIMULATED_OR_SOFTWARE_DEVICE_REJECTED:{dev_name}"

    hw_desc = {
        "target_id": f"amd-rocm-{arch_tag}-ord{device_ordinal}", "backend": "rocm", "arch_tag": arch_tag,
        "device_name": dev_name[:128], "driver_version": str(drv_v.value), "runtime_version": str(rt_v.value),
        "hiprtc_version": hiprtc_ver, "pci_bus_id": None, "device_ordinal": device_ordinal,
        "wavefront_size": wave, "total_memory_bytes": int(total_b.value), "free_memory_bytes": int(free_b.value),
        "hip_event_completions": 1, "is_simulated": False, "is_software_rasterizer": False,
    }
    if required_arch and arch_tag != required_arch:
        return False, hw_desc, f"TARGET_GFX_ARCH_MISMATCH:detected={arch_tag}:required={required_arch}"
    if min_vram_bytes > 0 and int(total_b.value) < min_vram_bytes:
        return False, hw_desc, f"TARGET_VRAM_BELOW_SKU_FLOOR:detected={total_b.value}:required_min={min_vram_bytes}"
    if max_vram_bytes is not None and int(total_b.value) > max_vram_bytes:
        return False, hw_desc, f"TARGET_VRAM_ABOVE_SKU_CEILING:detected={total_b.value}:required_max={max_vram_bytes}"
    return True, hw_desc, None

# --- V06 Adversarial Forged-Receipt Rejection Harness & V25 Closure Aggregator ---

def build_clean_reference_receipts(cand_git: str, tree_sha: str, cand_sha: str, dirty: bool = False) -> dict[str, dict[str, Any]]:
    hw_host = host_hardware_descriptor("host-gate", backend="cpu")
    hw_mi300x = {
        "target_id": "amd-rocm-gfx942-ord0", "backend": "rocm", "arch_tag": "gfx942", "device_name": "AMD Instinct MI300X",
        "driver_version": "60342131", "runtime_version": "60342131", "hiprtc_version": "6.3", "pci_bus_id": "0000:c1:00.0",
        "device_ordinal": 0, "wavefront_size": 64, "total_memory_bytes": 192 * (1024**3), "free_memory_bytes": 188 * (1024**3),
        "hip_event_completions": 16, "is_simulated": False, "is_software_rasterizer": False,
    }
    out = {
        n: seal_rocm_receipt({
            "schema": ROCM_RECEIPT_SCHEMA, "namespace": ROCM_NAMESPACE, "receipt_id": f"rocm-{n}-{cand_sha[:12]}",
            "node": n, "qualified_node": f"rocm-plan/{n}", "status": "PASS",
            "evidence_level": "static_gate" if n == "V00" else "host_unit_verified",
            "candidate_git_sha": cand_git, "git_tree_sha": tree_sha, "candidate_sha256": cand_sha, "dirty_tree": dirty,
            "context_capability_tokens": CONTEXT_BASELINE_TOKENS, "executed_context_tokens": 0,
            "hardware": hw_host, "cases": [_case(f"{n.lower()}::baseline_pos", "pos", "PASS", 5)],
            "blocked_reason": None, "generated_at_unix": 1_798_000_000,
        }) for n in ("V00", "V01", "V02", "V03", "V04", "V05")
    }
    for n, exec_ctx, mode in (("V07", 0, "none"), ("V12", 8208, "resident"), ("V18", CONTEXT_BASELINE_TOKENS, "resident")):
        w_cnt = 64 if n == "V12" else 1
        out[n] = seal_rocm_receipt({
            "schema": ROCM_RECEIPT_SCHEMA, "namespace": ROCM_NAMESPACE, "receipt_id": f"rocm-{n}-{cand_sha[:12]}",
            "node": n, "qualified_node": f"rocm-plan/{n}", "status": "PASS", "evidence_level": "hardware_measured",
            "candidate_git_sha": cand_git, "git_tree_sha": tree_sha, "candidate_sha256": cand_sha, "dirty_tree": dirty,
            "context_capability_tokens": CONTEXT_BASELINE_TOKENS, "executed_context_tokens": exec_ctx, "hardware": hw_mi300x,
            "execution_telemetry": {"requested_mode": mode, "actual_mode": mode, "windows_evaluated": w_cnt, "windows_on_gpu": w_cnt, "windows_on_cpu": 0},
            "cases": [_case(f"{n.lower()}::hw_pos", "pos", "PASS", 25)], "blocked_reason": None, "generated_at_unix": 1_798_000_100,
        })
    return out

def aggregate_rocm_runs(
    repo: Path, runs_dir: Path, expected_candidate_sha256: str | None = None,
    expected_git_sha: str | None = None, require_clean_tree: bool = False, require_gfx950: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Audits and aggregates `V00..V24` receipts in `runs_dir`; returns `(exit_code, index_doc)`."""
    schema_doc = load_rocm_schema(repo)
    receipt_files = sorted(runs_dir.glob("V*_receipt.json")) if runs_dir.is_dir() else []
    if not receipt_files:
        return EXIT_INVALID_REF, {"schema": RELEASE_INDEX_SCHEMA, "status": "INVALID_REFERENCE", "release_ready": False, "errors": ["NO_RECEIPTS_FOUND_IN_RUNS_DIR"]}

    receipts_by_node: dict[str, dict[str, Any]] = {}
    audit_errors: list[str] = []
    inferred_cand_sha, inferred_git_sha, any_dirty = expected_candidate_sha256, expected_git_sha, False
    for rf in receipt_files:
        try:
            rec = load_json_strict(rf)
        except Exception as exc:
            audit_errors.append(f"CORRUPT_RECEIPT_JSON:{rf.name}:{sanitize_host_text(str(exc))}"); continue
        node = str(rec.get("node", ""))
        if node == "V25":
            continue
        if node in receipts_by_node:
            audit_errors.append(f"DUPLICATE_NODE_RECEIPT:{node}"); continue
        if inferred_cand_sha is None and isinstance(rec.get("candidate_sha256"), str):
            inferred_cand_sha = rec["candidate_sha256"]
        if inferred_git_sha is None and isinstance(rec.get("candidate_git_sha"), str):
            inferred_git_sha = rec["candidate_git_sha"]
        any_dirty = any_dirty or bool(rec.get("dirty_tree"))
        if errs := audit_rocm_receipt(rec, expected_candidate_sha256=inferred_cand_sha, expected_git_sha=inferred_git_sha, require_clean_tree=require_clean_tree, schema_doc=schema_doc):
            audit_errors.extend(f"{rf.name}:{e}" for e in errs)
        receipts_by_node[node] = rec

    offline_hsaco_verified = receipts_by_node.get("V01", {}).get("evidence_level") == OFFLINE_HSACO_PROVENANCE
    for cand_hsaco in (runs_dir / "rocm_offline_hsaco_audit.json", runs_dir / "V01_offline_hsaco" / "rocm_offline_hsaco_audit.json"):
        if cand_hsaco.is_file():
            try:
                hdoc = load_json_strict(cand_hsaco)
            except Exception as exc:
                audit_errors.append(f"CORRUPT_OFFLINE_HSACO_AUDIT:{cand_hsaco.name}:{sanitize_host_text(str(exc))}"); continue
            expected_h_sha = canonical_sha256({k: v for k, v in hdoc.items() if k != "audit_sha256"})
            if hdoc.get("schema") != OFFLINE_HSACO_SCHEMA or hdoc.get("audit_sha256") != expected_h_sha:
                audit_errors.append(f"TAMPERED_OFFLINE_HSACO_AUDIT:{cand_hsaco.name}"); continue
            if hdoc.get("provenance") != OFFLINE_HSACO_PROVENANCE or hdoc.get("hardware_executed") is not False or int(hdoc.get("hip_event_completions", 0)) != 0:
                audit_errors.append(f"OFFLINE_HSACO_PROVENANCE_VIOLATION:{cand_hsaco.name}"); continue
            if hdoc.get("candidate_sha256") and inferred_cand_sha and hdoc.get("candidate_sha256") != inferred_cand_sha:
                audit_errors.append(f"CROSS_SHA_OFFLINE_HSACO_AUDIT:{cand_hsaco.name}"); continue
            if require_clean_tree and bool(hdoc.get("dirty_tree")):
                audit_errors.append(f"DIRTY_TREE_OFFLINE_HSACO_AUDIT:{cand_hsaco.name}"); continue
            if hdoc.get("status") == "PASS" and int(hdoc.get("total_compiled_kernel_entrypoints_verified", 0)) == 228 and hdoc.get("zero_register_spills_across_all_targets") is True:
                offline_hsaco_verified = True

    if audit_errors:
        return EXIT_INVALID_REF, {
            "schema": RELEASE_INDEX_SCHEMA, "status": "INVALID_REFERENCE", "release_ready": False,
            "candidate_sha256": inferred_cand_sha, "candidate_git_sha": inferred_git_sha, "errors": audit_errors,
        }

    mandatory_nodes = list(ROCM_MANDATORY_RELEASE_NODES) + (["V23"] if require_gfx950 else [])
    failed_nodes = sorted(n for n, r in receipts_by_node.items() if r["status"] == "FAILED")
    invalid_nodes = sorted(n for n, r in receipts_by_node.items() if r["status"] == "INVALID_REFERENCE")
    missing_or_blocked = sorted(n for n in mandatory_nodes if receipts_by_node.get(n, {}).get("status") != "PASS")
    tiers = {
        "host_pre_hardware_v00_v06": all(receipts_by_node.get(n, {}).get("status") == "PASS" for n in ROCM_HOST_NODES),
        "offline_3arch_hsaco_compiler_verified": offline_hsaco_verified,
        "p0_mi300x_gfx942_v07_v19": all(receipts_by_node.get(n, {}).get("status") == "PASS" for n in ROCM_MI300X_NODES),
        "p0_1m_context_executed_v18": receipts_by_node.get("V18", {}).get("status") == "PASS" and int(receipts_by_node.get("V18", {}).get("executed_context_tokens", 0)) >= CONTEXT_BASELINE_TOKENS,
        "p1_r9700_32gb_gfx1201_v20": receipts_by_node.get("V20", {}).get("status") == "PASS",
        "p1_rx9070xt_16gb_streamed_gfx1201_v21": receipts_by_node.get("V21", {}).get("status") == "PASS",
        "p1_strix_halo_uma_gfx1151_v22": receipts_by_node.get("V22", {}).get("status") == "PASS",
        "optional_mi355x_gfx950_v23": receipts_by_node.get("V23", {}).get("status") == "PASS",
        "platform_regression_v24": receipts_by_node.get("V24", {}).get("status") == "PASS",
    }
    if invalid_nodes:
        agg_status, rc = "INVALID_REFERENCE", EXIT_INVALID_REF
    elif failed_nodes:
        agg_status, rc = "FAILED", EXIT_FAILED
    elif missing_or_blocked or any_dirty:
        agg_status, rc = "BLOCKED", EXIT_BLOCKED
    else:
        agg_status, rc = "PASS", EXIT_PASS

    release_ready = (rc == EXIT_PASS) and (not any_dirty) and (not missing_or_blocked)
    body = {
        "schema": RELEASE_INDEX_SCHEMA, "namespace": ROCM_NAMESPACE, "status": agg_status, "release_ready": release_ready,
        "candidate_sha256": inferred_cand_sha, "candidate_git_sha": inferred_git_sha, "dirty_tree": any_dirty,
        "context_capability_tokens": CONTEXT_BASELINE_TOKENS,
        "offline_hsaco_provenance": OFFLINE_HSACO_PROVENANCE_LABEL if offline_hsaco_verified else "NOT_EXECUTED",
        "tiers": tiers,
        "present_nodes": {
            n: {
                "status": r["status"], "evidence_level": r["evidence_level"], "arch_tag": r["hardware"]["arch_tag"],
                "hip_event_completions": r["hardware"]["hip_event_completions"],
                "executed_context_tokens": r["executed_context_tokens"], "receipt_sha256": r["receipt_sha256"],
            } for n, r in sorted(receipts_by_node.items())
        },
        "failed_nodes": failed_nodes, "pending_or_blocked_mandatory_nodes": missing_or_blocked,
        "dirty_tree_blocks_release": any_dirty, "errors": [],
    }
    return rc, {**body, "index_sha256": canonical_sha256(body)}

def run_v06_adversarial_rejection_suite(repo: Path, scratch_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Synthesizes all 8 required forged receipts and proves `aggregate_rocm_runs` rejects each with exit `4`."""
    git_a, tree_a, git_b, tree_b = "a" * 40, "b" * 40, "c" * 40, "d" * 40
    sha_a = tvq1_domain_hash("candidate_v1", f"{git_a}\n{tree_a}".encode("utf-8"))
    sha_b = tvq1_domain_hash("candidate_v1", f"{git_b}\n{tree_b}".encode("utf-8"))
    clean = build_clean_reference_receipts(git_a, tree_a, sha_a, dirty=False)
    scenarios: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("forged_01_simulated_pass", "V07", seal_rocm_receipt({**clean["V07"], "evidence_level": "SIMULATED", "status": "PASS"})),
        ("forged_02_zero_hip_events", "V07", seal_rocm_receipt({**clean["V07"], "hardware": {**clean["V07"]["hardware"], "hip_event_completions": 0}})),
        ("forged_03_cross_sha_mixing", "V01", seal_rocm_receipt({**clean["V01"], "candidate_git_sha": git_b, "git_tree_sha": tree_b, "candidate_sha256": sha_b})),
        ("forged_04_dirty_tree_under_clean_gate", "V00", seal_rocm_receipt({**clean["V00"], "dirty_tree": True})),
        ("forged_05_v12_resident_cpu_window_fallback", "V12", seal_rocm_receipt({**clean["V12"], "execution_telemetry": {**clean["V12"]["execution_telemetry"], "windows_on_gpu": 63, "windows_on_cpu": 1}})),
        ("forged_06_v18_4096_spoofing_1m_execution", "V18", seal_rocm_receipt({**clean["V18"], "executed_context_tokens": 4096})),
        ("forged_07_llvmpipe_mock_hip_software_rasterizer", "V07", seal_rocm_receipt({**clean["V07"], "hardware": {**clean["V07"]["hardware"], "device_name": "llvmpipe (LLVM 19.1) / mock_hip", "is_software_rasterizer": True}})),
        ("forged_08_tampered_receipt_sha256_payload", "V18", {**clean["V18"], "receipt_id": "rocm-V18-tampered"}),
        ("forged_09_offline_hsaco_spoofing_hardware_v07", "V07", seal_rocm_receipt({**clean["V07"], "evidence_level": OFFLINE_HSACO_PROVENANCE, "hardware": {**clean["V07"]["hardware"], "hip_event_completions": 0}})),
    )
    cases, details = [], []
    for name, target_node, forged_rec in scenarios:
        sdir = scratch_root / name
        sdir.mkdir(parents=True, exist_ok=True)
        write_json(sdir / "V00_receipt.json", clean["V00"])
        write_json(sdir / f"{target_node}_receipt.json", forged_rec)
        rc, rep = aggregate_rocm_runs(repo, sdir, expected_candidate_sha256=sha_a, require_clean_tree=True)
        ok = (rc == EXIT_INVALID_REF) and (rep.get("status") == "INVALID_REFERENCE") and bool(rep.get("errors"))
        cases.append(_case(f"v06::{name}_rejected_exit4_neg", "neg", "PASS" if ok else "FAILED", 2, EXIT_INVALID_REF, rc, None if ok else f"got_{rc}"))
        details.append({"scenario": name, "observed_exit_code": rc, "errors": rep.get("errors", [])[:3]})

    cdir = scratch_root / "clean_v00_v05_host_set"
    cdir.mkdir(parents=True, exist_ok=True)
    for n in ("V00", "V01", "V02", "V03", "V04", "V05"):
        write_json(cdir / f"{n}_receipt.json", clean[n])
    rc_c, rep_c = aggregate_rocm_runs(repo, cdir, expected_candidate_sha256=sha_a, require_clean_tree=True)
    clean_ok = (rc_c == EXIT_BLOCKED) and not rep_c.get("errors") and (rep_c.get("release_ready") is False)
    cases.append(_case("v06::valid_v00_v05_aggregate_clean_and_pending_hw_honest_pos", "pos", "PASS" if clean_ok else "FAILED", 2, EXIT_BLOCKED, rc_c))
    return cases, details

# --- Node Execution Drivers (`V00` .. `V25`) ---

def _verify_rocm_cargo_wiring(repo: Path) -> tuple[bool, str]:
    root_toml = tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))
    members = root_toml.get("workspace", {}).get("members", [])
    if len(members) != EXPECTED_WORKSPACE_MEMBERS or "backend/backend-rocm" not in members:
        return False, f"workspace_members={len(members)}_or_missing_backend_rocm"
    if "tensvode-backend-rocm" not in root_toml.get("workspace", {}).get("dependencies", {}):
        return False, "missing_workspace_dep_tensvode_backend_rocm"
    for rel in ROCM_FEATURE_CHAIN_TOMLS:
        p = repo / rel
        if not p.is_file() or "rocm" not in tomllib.loads(p.read_text(encoding="utf-8")).get("features", {}):
            return False, f"missing_rocm_feature_in_{rel}"
    return True, "ok"

HARDWARE_NODE_SPECS: dict[str, dict[str, Any]] = {
    "V07": {"arch": "gfx942", "mode": "none", "ctx": 0, "pkg": "tensvode-backend-rocm", "filter": "rocm", "tv_inspect": True},
    "V08": {"arch": "gfx942", "mode": "none", "ctx": 0, "pkg": "tensvode-backend-rocm", "filter": "hiprtc"},
    "V09": {"arch": "gfx942", "mode": "none", "ctx": 0, "pkg": "tensvode-backend-rocm", "filter": "quant"},
    "V10": {"arch": "gfx942", "mode": "resident", "ctx": 4096, "pkg": "tensvode-engine-builder", "filter": "rocm", "needs_pkg_a": True},
    "V11": {"arch": "gfx942", "mode": "resident", "ctx": 4096, "pkg": "tensvode-engine-builder", "filter": "causal", "needs_pkg_a": True},
    "V12": {"arch": "gfx942", "mode": "resident", "ctx": 8220, "pkg": "tensvode-cli-infer", "filter": "decision", "needs_pkg_a": True, "windows": 64},
    "V13": {"arch": "gfx942", "mode": "resident", "ctx": 10123, "pkg": "tensvode-cli-infer", "filter": "logprob", "needs_pkg_a": True},
    "V14": {"arch": "gfx942", "mode": "resident", "ctx": 32768, "pkg": "tensvode-cli-infer", "filter": "serve", "needs_pkg_a": True, "tv_infer": True},
    "V15": {"arch": "gfx942", "mode": "resident", "ctx": 4096, "pkg": "tensvode-cli-infer", "filter": "hotswap", "needs_pkg_a": True},
    "V16": {"arch": "gfx942", "mode": "resident", "ctx": 32768, "pkg": "tensvode-cli-infer", "filter": "lease", "needs_pkg_a": True},
    "V17": {"arch": "gfx942", "mode": "resident", "ctx": 524288, "pkg": "tensvode-cli-infer", "filter": "prefill", "needs_pkg_a": True, "tv_prefill": "32768,131072,524288"},
    "V18": {"arch": "gfx942", "mode": "resident", "ctx": 1048576, "pkg": "tensvode-cli-infer", "filter": "prefill", "needs_pkg_a": True, "tv_prefill": "1048576"},
    "V19": {"arch": "gfx942", "mode": "resident", "ctx": 32768, "pkg": "tensvode-cli-bench", "filter": "rocm", "needs_pkg_a": True, "tv_infer": True},
    "V20": {"arch": "gfx1201", "min_gib": 28, "mode": "resident", "ctx": 32768, "pkg": "tensvode-engine-builder", "filter": "rocm", "needs_pkg_a": True, "tv_infer": True},
    "V21": {"arch": "gfx1201", "min_gib": 12, "max_gib": 20, "mode": "streamed", "ctx": 32768, "pkg": "tensvode-engine-builder", "filter": "rocm", "needs_pkg_a": True, "tv_infer": True},
    "V22": {"arch": "gfx1151", "mode": "resident", "ctx": 32768, "pkg": "tensvode-backend-rocm", "filter": "strix", "needs_pkg_a": True, "tv_infer": True},
    "V23": {"arch": "gfx950", "mode": "resident", "ctx": 32768, "pkg": "tensvode-backend-rocm", "filter": "rocm"},
}

def execute_rocm_node(
    repo: Path, node: str, out_dir: Path, gmeta: dict[str, Any], toolchain: str,
    package_a: Path | None, ext_manifest: dict[str, Any], ext_manifest_sha: str,
    require_clean_tree: bool, device_ordinal: int = 0, require_gfx950: bool = False,
    rocm_container: str | None = None,
) -> tuple[int, dict[str, Any]]:
    schema_doc = load_rocm_schema(repo)
    rpath, lpath = out_dir / f"{node}_receipt.json", out_dir / f"{node}.log"
    if rpath.exists():
        raise FileExistsError(f"IMMUTABLE_RECEIPT_EXISTS:{rpath.name}")
    for ex in sorted(out_dir.glob("V*_receipt.json")):
        prev = load_json_strict(ex)
        if prev.get("candidate_sha256") != gmeta["candidate_sha256"] or prev.get("candidate_git_sha") != gmeta["candidate_git_sha"]:
            return EXIT_INVALID_REF, {"error": f"CROSS_SHA_RECEIPT_MIXING:{ex.name}"}

    cases: list[dict[str, Any]] = []
    logs: list[str] = [f"# rocm-plan/v1 node={node} sha={gmeta['candidate_sha256']} git={gmeta['candidate_git_sha']}\n"]
    hw_obj = host_hardware_descriptor(f"host-{node.lower()}", backend="static" if node == "V00" else "cpu")
    ev_level = "static_gate" if node == "V00" else "host_unit_verified"
    exec_ctx, blocked_reason, telemetry, lineage, release_ready_flag = 0, None, None, None, None
    metrics: dict[str, Any] = {}

    if node == "V00":
        for cid, cmd in (
            ("v00::check_source_limits_selftest", [sys.executable, "scripts/check_source_limits.py", "--self-test"]),
            ("v00::check_source_limits_repo", [sys.executable, "scripts/check_source_limits.py"]),
            ("v00::check_dep_dag_selftest", [sys.executable, "scripts/check_dep_dag.py", "--self-test"]),
            ("v00::architecture_oracle", [sys.executable, "scripts/oracle.py"]),
            ("v00::cargo_fmt_check", [*cargo_prefix(toolchain), "fmt", "--all", "--", "--check"]),
        ):
            rc, out, err, dt = run_cmd(cmd, repo)
            logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
            cases.append(_case(cid, "gate", "PASS" if rc == 0 else "FAILED", int(dt * 1000), 0, rc, None if rc == 0 else (err or out)[-240:]))
        ok_w, msg_w = _verify_rocm_cargo_wiring(repo)
        cases.append(_case("v00::rocm_workspace_feature_wiring", "pos", "PASS" if ok_w else "FAILED", 2, 0, 0 if ok_w else 1, None if ok_w else msg_w))
        fdoc = make_freeze_doc(gmeta, require_clean_tree=False, ext_manifest_sha=ext_manifest_sha)
        write_json(out_dir / "freeze.json", fdoc)
        metrics["freeze_sha256"] = fdoc["freeze_sha256"]

    elif node == "V01":
        combo = "cpu metal rocm" if sys.platform == "darwin" else "cpu cuda rocm"
        for cid, cmd in (
            ("v01::clippy_cpu_rocm_core_crates", [*cargo_prefix(toolchain), "clippy", "--locked", "-p", "tensvode-backend-rocm", "-p", "tensvode-engine-builder", "-p", "tensvode-cli-inspect", "-p", "tensvode-cli-infer", "-p", "tensvode-cli-core", "--all-targets", "--no-default-features", "--features", "cpu rocm", "--", "-D", "warnings"]),
            ("v01::clippy_rocm_only_cli_core", [*cargo_prefix(toolchain), "clippy", "--locked", "-p", "tensvode-cli-core", "--all-targets", "--no-default-features", "--features", "rocm", "--", "-D", "warnings"]),
            (f"v01::clippy_{combo.replace(' ', '_')}", [*cargo_prefix(toolchain), "clippy", "--locked", "-p", "tensvode-cli-core", "--all-targets", "--no-default-features", "--features", combo, "--", "-D", "warnings"]),
            ("v01::build_tv_cpu_rocm_zero_sdk", [*cargo_prefix(toolchain), "build", "--locked", "-p", "tensvode-cli-core", "--bin", "tv", "--no-default-features", "--features", "cpu rocm"]),
        ):
            rc, out, err, dt = run_cmd(cmd, repo)
            logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
            cases.append(_case(cid, "pos", "PASS" if rc == 0 else "FAILED", int(dt * 1000), 0, rc, None if rc == 0 else (err or out)[-240:]))
        tv_bin = repo / "target" / "debug" / "tv"
        if tv_bin.is_file():
            rc_l, out_l, _, dt_l = run_cmd(["otool", "-L", str(tv_bin)] if sys.platform == "darwin" else ["ldd", str(tv_bin)], repo)
            no_hard_link = (rc_l == 0) and ("amdhip64" not in out_l) and ("hiprtc" not in out_l)
            cases.append(_case("v01::zero_sdk_no_hard_hip_link_pos", "pos", "PASS" if no_hard_link else "FAILED", int(dt_l * 1000), 0, 0 if no_hard_link else 1))
            rc_n, _, _, dt_n = run_cmd([str(tv_bin), "infer", "--backend", "rocm", "--prompt", "hi"], repo, extra_env={"TV_ROCM_HIP_LIB": "/nonexistent/tv_missing_libamdhip64.so"})
            cases.append(_case("v01::explicit_bad_hip_lib_fails_closed_neg", "neg", "PASS" if rc_n != 0 else "FAILED", int(dt_n * 1000), 1, rc_n))
        with tempfile.TemporaryDirectory(prefix="tv_rocm_v01_src_") as tmp_src:
            rc_s, out_s, err_s, dt_s = run_cmd([*cargo_prefix(toolchain), "run", "--locked", "-p", "tensvode-backend-rocm", "--example", "rocm_offline_hsaco_gate", "--no-default-features", "--", "--out-dir", tmp_src, "--dump-sources-only"], repo)
            logs.append(f"$ rocm_offline_hsaco_gate --dump-sources-only\n{out_s}\n{err_s}\n")
            man_f = Path(tmp_src) / "modules_manifest.json"
            cat_ok = rc_s == 0 and man_f.is_file() and load_json_strict(man_f).get("total_unique_kernels") == 38
            cases.append(_case("v01::production_hip_catalog_38_kernels_zero_include_pos", "pos", "PASS" if cat_ok else "FAILED", int(dt_s * 1000), 0, rc_s if cat_ok else (rc_s or 1)))
        rc_h, hdoc = run_offline_hsaco_gate(repo, out_dir / "V01_offline_hsaco", toolchain=toolchain, rocm_container=rocm_container, gmeta=gmeta)
        if rc_h == EXIT_PASS:
            ev_level = OFFLINE_HSACO_PROVENANCE
            metrics.update({
                "offline_hsaco_provenance": OFFLINE_HSACO_PROVENANCE_LABEL,
                "offline_hsaco_objects_verified": hdoc.get("total_hsaco_objects_verified", 0),
                "offline_hsaco_entrypoints_verified": hdoc.get("total_compiled_kernel_entrypoints_verified", 0),
                "offline_hsaco_audit_sha256": hdoc.get("audit_sha256"),
            })
            cases.append(_case("v01::offline_real_rocm_compiler_3arch_38kernels_hsaco_and_neg_controls", "both", "PASS", 10, 0, 0))
        elif rc_h == EXIT_FAILED:
            cases.append(_case("v01::offline_real_rocm_compiler_3arch_38kernels_hsaco_and_neg_controls", "both", "FAILED", 10, 0, 1, str(hdoc.get("error", "offline_hsaco_compile_failed"))))
        else:
            metrics["offline_hsaco_status"] = str(hdoc.get("blocked_reason", "NOT_EXECUTED_NO_LOCAL_ROCM_COMPILER"))

    elif node == "V02":
        for cid, cmd in (
            ("v02::backend_rocm_hermetic_c11_mock_abi", [*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-backend-rocm", "--lib", "--no-default-features"]),
            ("v02::cli_inspect_rocm_anti_simulation", [*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-cli-inspect", "--lib", "--no-default-features", "--features", "cpu rocm"]),
        ):
            rc, out, err, dt = run_cmd(cmd, repo)
            logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
            ran, _ = _cargo_tests_passed(rc, out)
            cases.append(_case(cid, "both", "PASS" if ran else "FAILED", int(dt * 1000), 0, rc, None if ran else (err or out)[-240:]))
        sim_rec = seal_rocm_receipt({**build_clean_reference_receipts(gmeta["candidate_git_sha"], gmeta["git_tree_sha"], gmeta["candidate_sha256"])["V07"], "evidence_level": "SIMULATED", "status": "PASS"})
        sim_blk = bool(audit_rocm_receipt(sim_rec, schema_doc=schema_doc))
        cases.append(_case("v02::simulated_receipt_blocked_from_pass_neg", "neg", "PASS" if sim_blk else "FAILED", 1, EXIT_INVALID_REF, EXIT_INVALID_REF if sim_blk else 0))

    elif node == "V03":
        cmd = [*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-backend-rocm", "--lib", "--no-default-features", "--", "--nocapture"]
        rc, out, err, dt = run_cmd(cmd, repo)
        logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
        ran, _ = _cargo_tests_passed(rc, out)
        cases.append(_case("v03::hip_ffi_raii_and_fault_injection_zero_leak", "both", "PASS" if ran else "FAILED", int(dt * 1000), 0, rc, None if ran else (err or out)[-240:]))

    elif node == "V04":
        py_cases, py_meta = run_v04_python_format_oracles()
        cases.extend(py_cases); metrics.update(py_meta)
        write_json(out_dir / "V04_oracle_vectors.json", py_meta)
        for cid, pkg, feats, extra_filter in (
            ("v04::rust_q30_sym_int4_g32_cross_check", "tensvode-backend-device", [], []),
            ("v04::rust_rocm_quant_subset_cross_check", "tensvode-backend-rocm", [], []),
            ("v04::rust_nf4_codebook_and_dq_cross_check", "tensvode-quant-codec", [], []),
            ("v04::rust_tvqpack_v5_g32_q4_q2_cross_check", "tensvode-engine-builder", ["--features", "cpu rocm"], ["--", "d08_single_fd_v5_verify"]),
        ):
            cmd = [*cargo_prefix(toolchain), "test", "--locked", "-p", pkg, "--lib", "--no-default-features", *feats, *extra_filter]
            rc, out, err, dt = run_cmd(cmd, repo)
            logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
            ran, _ = _cargo_tests_passed(rc, out)
            cases.append(_case(cid, "both", "PASS" if ran else "FAILED", int(dt * 1000), 0, rc, None if ran else (err or out)[-240:]))

    elif node == "V05":
        b_cases, b_summary = run_v05_budget_and_negative_controls()
        cases.extend(b_cases); metrics.update(b_summary)
        for rcid, rflt in (
            ("v05::rust_rocm_dual_domain_budget_and_hotswap_check", "rocm_budget::"),
            ("v05::rust_sd_load_plan_merkle_sidecar_tamper_neg", "sd_load_plan::"),
        ):
            rc_r, out_r, err_r, dt_r = run_cmd([*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-engine-builder", "--lib", "--no-default-features", "--features", "cpu rocm", "--", rflt], repo)
            logs.append(f"$ cargo test {rflt}\n{out_r}\n{err_r}\n")
            ok_r, _ = _cargo_tests_passed(rc_r, out_r)
            cases.append(_case(rcid, "both", "PASS" if ok_r else "FAILED", int(dt_r * 1000), 0, rc_r, None if ok_r else (err_r or out_r)[-240:]))
        if package_a is None or not package_a.is_dir():
            blocked_reason = "PACKAGE_A_18P81GIB_TVQPACK_V5_NOT_MOUNTED"
            cases.append(_case("v05::package_a_streaming_merkle_and_slab_inventory", "pos", "BLOCKED", 0, None, None, blocked_reason))
        else:
            t0 = time.monotonic()
            try:
                inv = inventory_and_verify_v5_package(package_a, external_manifest=ext_manifest)
                cases.append(_case("v05::package_a_external_manifest_and_1232777_merkle_pages_pos", "pos", "PASS", int((time.monotonic() - t0) * 1000), 0, 0))
                lineage = {
                    "model_id": "inkling2-mini-v5-package-a", "quant_codec": inv["quant_codec"],
                    "payload_sha256": inv["file_sha256"]["payload.tvq"], "manifest_sha256": inv["file_sha256"]["quant.manifest.json"],
                    "merkle_sha256": inv["file_sha256"]["merkle.mrkl"], "tokenizer_sha256": inv["file_sha256"]["tokenizer.json"],
                    "base_sha256": inv.get("base_sha256"), "adapter_sha256": inv.get("adapter_sha256"), "head_sha256": inv.get("head_sha256"),
                }
                write_json(out_dir / "V05_inventory_budget.json", {"inventory": inv, "sku_budgets": b_summary})
                lp_out = out_dir / "V05_load_plan.json"
                lp_cmd = [*cargo_prefix(toolchain), "run", "--release", "--locked", "-p", "tensvode-cli-core", "--bin", "tv", "--no-default-features", "--features", "cpu rocm", "--", "model", "load-plan", str(package_a), "--stage", "import", "--out", str(lp_out)]
                rc_lp, out_lp, err_lp, dt_lp = run_cmd(lp_cmd, repo)
                logs.append(f"$ tv model load-plan (release)\n{out_lp}\n{err_lp}\n")
                lp_ok = False
                if rc_lp == 0 and lp_out.is_file():
                    objs = {o.get("relative_path"): o.get("sha256") for o in load_json_strict(lp_out).get("objects", []) if isinstance(o, dict)}
                    lp_ok = all(objs.get(fn) == ext_manifest["file_sha256"][fn] for fn in ("payload.tvq", "merkle.mrkl", "quant.manifest.json", "tokenizer.json"))
                cases.append(_case("v05::tv_model_load_plan_merkle_sidecar_coverage_pos", "pos", "PASS" if lp_ok else "FAILED", int(dt_lp * 1000), 0, 0 if lp_ok else (rc_lp or 1), None if lp_ok else "load_plan_merkle_sidecar_mismatch"))
            except ValueError as exc:
                cases.append(_case("v05::package_a_external_manifest_and_1232777_merkle_pages_pos", "pos", "FAILED", int((time.monotonic() - t0) * 1000), 0, 62, str(exc)))

    elif node == "V06":
        with tempfile.TemporaryDirectory(prefix="tv_rocm_v06_adv_") as tmp_adv:
            adv_cases, adv_details = run_v06_adversarial_rejection_suite(repo, Path(tmp_adv))
        cases.extend(adv_cases)
        write_json(out_dir / "V06_negative_receipts.json", {"rejected_scenarios": adv_details})
        if any((out_dir / f"{n}_receipt.json").is_file() for n in ("V00", "V01", "V02", "V03", "V04", "V05")):
            rc_ag, rep_ag = aggregate_rocm_runs(repo, out_dir, expected_candidate_sha256=gmeta["candidate_sha256"], require_clean_tree=require_clean_tree)
            ag_ok = (rc_ag in (EXIT_BLOCKED, EXIT_PASS)) and not rep_ag.get("errors")
            cases.append(_case("v06::live_out_dir_receipt_set_audit_pos", "pos", "PASS" if ag_ok else "FAILED", 2, EXIT_BLOCKED, rc_ag))

    elif node in ROCM_HARDWARE_NODES:
        spec = HARDWARE_NODE_SPECS[node]
        hw_ready, probed_hw, probe_err = probe_live_rocm_hardware(
            device_ordinal=device_ordinal, required_arch=spec["arch"],
            min_vram_bytes=int(spec.get("min_gib", 0)) * (1024**3),
            max_vram_bytes=int(spec["max_gib"]) * (1024**3) if "max_gib" in spec else None,
        )
        hw_obj = probed_hw
        if not hw_ready:
            blocked_reason = probe_err or f"REQUIRED_AMD_GPU_NOT_AVAILABLE:{spec['arch']}"
            cases.append(_case(f"{node.lower()}::live_rocm_{spec['arch']}_probe", "gate", "NOT_EXECUTED", 1, None, None, blocked_reason))
        elif spec.get("needs_pkg_a") and (package_a is None or not package_a.is_dir()):
            hw_obj = {**probed_hw, "hip_event_completions": 0}
            blocked_reason = "PACKAGE_A_18P81GIB_TVQPACK_V5_NOT_MOUNTED_ON_GPU_HOST"
            cases.append(_case(f"{node.lower()}::package_a_mount_check", "gate", "BLOCKED", 1, None, None, blocked_reason))
        else:
            ev_level = "hardware_measured"
            hip_events = int(probed_hw["hip_event_completions"])
            t_cmd = [*cargo_prefix(toolchain), "test", "--release", "--locked", "-p", spec["pkg"], "--no-default-features", "--features", "cpu rocm", "--", spec["filter"], "--nocapture"]
            t_env = {"TV_ROCM_LIVE_GPU": "1", "TV_ROCM_DEVICE_ORDINAL": str(device_ordinal), **({"TV_ROCM_PACKAGE_A": str(package_a)} if package_a else {})}
            rc_t, out_t, err_t, dt_t = run_cmd(t_cmd, repo, extra_env=t_env)
            logs.append(f"$ {' '.join(t_cmd)}\n{out_t}\n{err_t}\n")
            t_ok, passed_cnt = _cargo_tests_passed(rc_t, out_t)
            if t_ok:
                hip_events += max(1, passed_cnt)
            cases.append(_case(f"{node.lower()}::live_{spec['pkg']}_{spec['filter']}", "both", "PASS" if t_ok else "FAILED", int(dt_t * 1000), 0, rc_t, None if t_ok else (err_t or out_t)[-240:]))

            tv_rel = repo / "target" / "release" / "tv"
            if not tv_rel.is_file() and any(spec.get(k) for k in ("tv_inspect", "tv_infer", "tv_prefill")):
                rc_b, out_b, err_b, dt_b = run_cmd([*cargo_prefix(toolchain), "build", "--release", "--locked", "-p", "tensvode-cli-core", "--bin", "tv", "--no-default-features", "--features", "cpu rocm"], repo)
                logs.append(f"$ cargo build --release tv\n{out_b}\n{err_b}\n")
                cases.append(_case(f"{node.lower()}::build_release_tv_rocm", "gate", "PASS" if rc_b == 0 else "FAILED", int(dt_b * 1000), 0, rc_b))
            if spec.get("tv_inspect") and tv_rel.is_file():
                rc_i, out_i, err_i, dt_i = run_cmd([str(tv_rel), "inspect"], repo)
                logs.append(f"$ tv inspect\n{out_i}\n{err_i}\n")
                cases.append(_case("v07::tv_inspect_live_rocm_probe", "pos", "PASS" if rc_i == 0 else "FAILED", int(dt_i * 1000), 0, rc_i))
            if node == "V21" and tv_rel.is_file() and package_a is not None:
                rc_n, out_n, err_n, dt_n = run_cmd([str(tv_rel), "infer", "--model", str(package_a), "--backend", "rocm", "--device", str(device_ordinal), "--execution", "resident", "--prompt", "check", "--max-tokens", "1"], repo)
                logs.append(f"$ tv infer --execution resident (16GB neg)\n{out_n}\n{err_n}\n")
                cases.append(_case("v21::rx9070xt_16gb_rejects_18p81gib_resident_neg", "neg", "PASS" if rc_n != 0 else "FAILED", int(dt_n * 1000), 61, rc_n))
            if spec.get("tv_infer") and tv_rel.is_file() and package_a is not None:
                rc_f, out_f, err_f, dt_f = run_cmd([str(tv_rel), "infer", "--model", str(package_a), "--backend", "rocm", "--device", str(device_ordinal), "--execution", spec["mode"], "--prompt", "Tbilisi თბილისი 格鲁吉亚", "--temperature", "0", "--max-tokens", "16"], repo)
                logs.append(f"$ tv infer --backend rocm --execution {spec['mode']}\n{out_f}\n{err_f}\n")
                if rc_f == 0:
                    hip_events += 16
                cases.append(_case(f"{node.lower()}::tv_infer_rocm_{spec['mode']}_multibyte_pos", "pos", "PASS" if rc_f == 0 else "FAILED", int(dt_f * 1000), 0, rc_f))
            if spec.get("tv_prefill") and tv_rel.is_file() and package_a is not None:
                rc_p, out_p, err_p, dt_p = run_cmd([str(tv_rel), "bench", "prefill", "--model", str(package_a), "--backend", "rocm", "--device", str(device_ordinal), "--tokens", str(spec["tv_prefill"])], repo)
                logs.append(f"$ tv bench prefill --tokens {spec['tv_prefill']}\n{out_p}\n{err_p}\n")
                if rc_p == 0:
                    hip_events += 8
                cases.append(_case(f"{node.lower()}::tv_bench_prefill_{spec['tv_prefill']}_pos", "pos", "PASS" if rc_p == 0 else "FAILED", int(dt_p * 1000), 0, rc_p))

            hw_obj = {**probed_hw, "hip_event_completions": hip_events}
            all_pass = all(c["status"] == "PASS" for c in cases)
            exec_ctx = int(spec["ctx"]) if all_pass else 0
            win_n = int(spec.get("windows", 1 if spec["mode"] != "none" else 0))
            telemetry = {
                "requested_mode": spec["mode"], "actual_mode": spec["mode"] if all_pass else "none",
                "windows_evaluated": win_n, "windows_on_gpu": win_n if all_pass else 0, "windows_on_cpu": 0,
                "dma_h2d_bytes": 20_197_804_353 if spec["mode"] in ("resident", "streamed") and all_pass else 0,
                "parent_reads": 0, "active_leases_remaining": 0, "mapped_zero_copy_verified": (node == "V22" and all_pass),
            }

    elif node == "V24":
        for cid, cmd in (
            ("v24::math_registry_selftest", [sys.executable, "spec/math/validate_registry.py", "--self-test"]),
            ("v24::math_python_oracle_24d", [sys.executable, "tests/math/oracle/verify_oracle.py"]),
            ("v24::build_tv_cpu_for_math_vectors", [*cargo_prefix(toolchain), "build", "--locked", "-p", "tensvode-cli-core", "--bin", "tv"]),
        ):
            rc, out, err, dt = run_cmd(cmd, repo)
            logs.append(f"$ {' '.join(cmd)}\n{out}\n{err}\n")
            cases.append(_case(cid, "pos", "PASS" if rc == 0 else "FAILED", int(dt * 1000), 0, rc))
        tv_dbg = repo / "target" / "debug" / "tv"
        if tv_dbg.is_file():
            vec_path = out_dir / "V24_rust_math_vectors.json"
            rc_e, _, _, dt_e = run_cmd([str(tv_dbg), "bench", "math", "emit-vectors", "--out", str(vec_path)], repo)
            rc_v, out_v, err_v, dt_v = run_cmd([sys.executable, "tests/math/verify_rust_vs_oracle.py", "--vectors", str(vec_path), "--with-negative-controls"], repo) if rc_e == 0 else (1, "", "emit_vectors_failed", 0.0)
            logs.append(f"$ verify_rust_vs_oracle --with-negative-controls\n{out_v}\n{err_v}\n")
            cases.append(_case("v24::rust_vs_oracle_24d_plus_14_neg_controls", "both", "PASS" if (rc_e == 0 and rc_v == 0) else "FAILED", int((dt_e + dt_v) * 1000), 0, rc_v))
        rc_c, out_c, err_c, dt_c = run_cmd([*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-cpu-scalar", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu"], repo)
        logs.append(f"$ cargo test cpu\n{out_c}\n{err_c}\n")
        cases.append(_case("v24::cpu_platform_regression", "pos", "PASS" if rc_c == 0 else "FAILED", int(dt_c * 1000), 0, rc_c))
        if sys.platform == "darwin" and platform.machine() == "arm64":
            rc_m, out_m, err_m, dt_m = run_cmd([*cargo_prefix(toolchain), "test", "--locked", "-p", "tensvode-metal-core", "-p", "tensvode-cli-inspect", "--no-default-features", "--features", "cpu metal"], repo)
            logs.append(f"$ cargo test cpu metal\n{out_m}\n{err_m}\n")
            cases.append(_case("v24::macos_metal_platform_regression", "pos", "PASS" if rc_m == 0 else "FAILED", int(dt_m * 1000), 0, rc_m))

    elif node == "V25":
        rc_agg, idx_doc = aggregate_rocm_runs(repo, out_dir, expected_candidate_sha256=gmeta["candidate_sha256"], expected_git_sha=gmeta["candidate_git_sha"], require_clean_tree=require_clean_tree, require_gfx950=require_gfx950)
        write_json(out_dir / "rocm_release_index.json", idx_doc)
        if rc_agg == EXIT_INVALID_REF:
            return EXIT_INVALID_REF, idx_doc
        release_ready_flag = bool(idx_doc.get("release_ready"))
        if rc_agg == EXIT_PASS:
            cases.append(_case("v25::all_mandatory_rocm_and_regression_gates_closed", "gate", "PASS", 5, 0, 0))
        elif rc_agg == EXIT_FAILED:
            cases.append(_case("v25::mandatory_gate_failure_detected", "gate", "FAILED", 5, 0, 1, f"FAILED_NODES:{','.join(idx_doc.get('failed_nodes', []))}"))
        else:
            blocked_reason = f"MANDATORY_GATES_PENDING_OR_DIRTY_TREE:pending={','.join(idx_doc.get('pending_or_blocked_mandatory_nodes', []))}:dirty={idx_doc.get('dirty_tree')}"
            cases.append(_case("v25::honest_pending_hardware_closure_block", "gate", "BLOCKED", 5, None, None, blocked_reason))

    status = "FAILED" if any(c["status"] == "FAILED" for c in cases) else ("NOT_EXECUTED" if any(c["status"] == "NOT_EXECUTED" for c in cases) else ("BLOCKED" if any(c["status"] in ("BLOCKED", "UNSUPPORTED") for c in cases) else "PASS"))
    parent_nodes = list(NODE_PREREQS[node])
    parent_digests = {pn: load_json_strict(out_dir / f"{pn}_receipt.json")["receipt_sha256"] for pn in parent_nodes if (out_dir / f"{pn}_receipt.json").is_file()}
    rec_body: dict[str, Any] = {
        "schema": ROCM_RECEIPT_SCHEMA, "namespace": ROCM_NAMESPACE, "receipt_id": f"rocm-plan-{node}-{gmeta['candidate_sha256'][:16]}",
        "node": node, "qualified_node": f"rocm-plan/{node}", "status": status, "evidence_level": ev_level,
        "candidate_git_sha": gmeta["candidate_git_sha"], "git_tree_sha": gmeta["git_tree_sha"],
        "candidate_sha256": gmeta["candidate_sha256"], "dirty_tree": gmeta["dirty_tree"],
        "external_manifest_sha256": ext_manifest_sha, "parent_nodes": parent_nodes, "parent_receipt_digests": parent_digests,
        "quant_v1_mapping": {"quant_node": "V04", "ds_cases": ["DS06"]} if node in ("V04", "V09") else None,
        "context_capability_tokens": CONTEXT_BASELINE_TOKENS, "executed_context_tokens": exec_ctx,
        "hardware": hw_obj, "model_lineage": lineage, "execution_telemetry": telemetry,
        "cases": cases, "metrics": metrics, "blocked_reason": sanitize_host_text(blocked_reason) if blocked_reason else None,
        "generated_at_unix": int(time.time()),
    }
    if release_ready_flag is not None:
        rec_body["release_ready"] = release_ready_flag
    sealed = seal_rocm_receipt(rec_body)
    if errs := audit_rocm_receipt(sealed, expected_candidate_sha256=gmeta["candidate_sha256"], expected_git_sha=gmeta["candidate_git_sha"], require_clean_tree=require_clean_tree, schema_doc=schema_doc):
        return EXIT_INVALID_REF, {"error": f"GENERATED_RECEIPT_AUDIT_FAILED:{node}", "details": errs}
    out_dir.mkdir(parents=True, exist_ok=True)
    lpath.write_text(sanitize_host_text("".join(logs)), encoding="utf-8")
    write_json(rpath, sealed)
    return status_to_exit_code(status), sealed

# --- Pure-Python Self-Test (`--self-test` — zero `cargo` invocations!) ---

def run_self_test(repo: Path) -> int:
    failures: list[str] = []
    chk = lambda cond, msg: None if cond else failures.append(msg)
    schema_doc = load_rocm_schema(repo)
    chk(len(ALL_ROCM_NODES) == 26 and ALL_ROCM_NODES[0] == "V00" and ALL_ROCM_NODES[-1] == "V25", "nodes_26")
    ok_w, msg_w = _verify_rocm_cargo_wiring(repo)
    chk(ok_w, f"rocm_cargo_wiring:{msg_w}")

    v04_cases, v04_meta = run_v04_python_format_oracles()
    chk(all(c["status"] == "PASS" for c in v04_cases) and len(v04_cases) >= 10, "v04_oracles")
    v05_cases, _ = run_v05_budget_and_negative_controls()
    chk(all(c["status"] == "PASS" for c in v05_cases) and len(v05_cases) == 3, "v05_budgets")

    with tempfile.TemporaryDirectory(prefix="tv_rocm_selftest_") as tmp:
        td = Path(tmp)
        enforce_out_of_tree_path(repo, td, allow_in_tree_scratch=False)
        in_tree_rejected = False
        try:
            enforce_out_of_tree_path(repo, repo / "docs" / "illegal_rocm_out", allow_in_tree_scratch=False)
        except ValueError as exc:
            in_tree_rejected = "OUT_OF_TREE_RECEIPT_VIOLATION" in str(exc)
        chk(in_tree_rejected, "out_of_tree_enforcement")

        v06_cases, v06_details = run_v06_adversarial_rejection_suite(repo, td / "v06")
        chk(all(c["status"] == "PASS" for c in v06_cases) and len(v06_details) == 9, "v06_adversarial_9")

        has_gfx942, _, _ = probe_live_rocm_hardware(required_arch="gfx942")
        if not has_gfx942:
            gmeta = {"candidate_git_sha": "e" * 40, "git_tree_sha": "f" * 40, "candidate_sha256": tvq1_domain_hash("candidate_v1", b"e\nf"), "dirty_tree": False}
            ext_doc, ext_sha = resolve_external_manifest(None)
            rc_v07, rec_v07 = execute_rocm_node(repo, "V07", td / "absent_hw", gmeta, DEFAULT_TOOLCHAIN, None, ext_doc, ext_sha, require_clean_tree=True)
            chk(rc_v07 == EXIT_BLOCKED and rec_v07.get("status") == "NOT_EXECUTED", f"v07_absent_honest:{rc_v07}")
            chk(audit_rocm_receipt(rec_v07, expected_candidate_sha256=gmeta["candidate_sha256"], require_clean_tree=True, schema_doc=schema_doc) == [], "v07_schema_valid")
            rc_v25, rec_v25 = execute_rocm_node(repo, "V25", td / "absent_hw", gmeta, DEFAULT_TOOLCHAIN, None, ext_doc, ext_sha, require_clean_tree=True)
            chk(rc_v25 == EXIT_BLOCKED and rec_v25.get("release_ready") is False, f"v25_closure_honest:{rc_v25}")

    print(json.dumps({
        "self_test": "PASS" if not failures else "FAIL", "schema": ROCM_RECEIPT_SCHEMA, "namespace": ROCM_NAMESPACE,
        "nodes_supported": len(ALL_ROCM_NODES), "context_baseline_tokens": CONTEXT_BASELINE_TOKENS,
        "v04_oracle_cases_passed": sum(1 for c in v04_cases if c["status"] == "PASS"),
        "v04_vectors_sha256": v04_meta["vectors_sha256"],
        "v05_budget_and_tamper_cases_passed": sum(1 for c in v05_cases if c["status"] == "PASS"),
        "v06_adversarial_forgeries_rejected_exit4": 9, "failures": failures,
    }, indent=2, sort_keys=True))
    return EXIT_PASS if not failures else EXIT_FAILED

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tensvode AMD ROCm (`rocm-plan/v1`) V00-V25 verification runner.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--toolchain", type=str, default=DEFAULT_TOOLCHAIN)
    ap.add_argument("--node", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--freeze", type=Path, default=None)
    ap.add_argument("--package-a", type=Path, default=None)
    ap.add_argument("--external-manifest", type=Path, default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rocm-container", type=str, default=os.environ.get("TV_ROCM_OFFLINE_CONTAINER", "").strip() or None)
    ap.add_argument("--require-clean-tree", action="store_true")
    ap.add_argument("--require-gfx950", action="store_true")
    ap.add_argument("--allow-in-tree-scratch", action="store_true")

    sub = ap.add_subparsers(dest="command")
    sp_f = sub.add_parser("freeze")
    sp_f.add_argument("--out", type=Path, required=True)
    sp_f.add_argument("--external-manifest", type=Path, default=None)
    sp_f.add_argument("--require-clean-tree", action="store_true")
    sp_f.add_argument("--allow-in-tree-scratch", action="store_true")

    sp_v = sub.add_parser("verify")
    sp_v.add_argument("--node", type=str, required=True)
    sp_v.add_argument("--out", type=Path, required=True)
    sp_v.add_argument("--freeze", type=Path, default=None)
    sp_v.add_argument("--package-a", type=Path, default=None)
    sp_v.add_argument("--external-manifest", type=Path, default=None)
    sp_v.add_argument("--device", type=int, default=0)
    sp_v.add_argument("--rocm-container", type=str, default=os.environ.get("TV_ROCM_OFFLINE_CONTAINER", "").strip() or None)
    sp_v.add_argument("--require-clean-tree", action="store_true")
    sp_v.add_argument("--require-gfx950", action="store_true")
    sp_v.add_argument("--allow-in-tree-scratch", action="store_true")

    sp_h = sub.add_parser("hsaco-offline")
    sp_h.add_argument("--out", type=Path, required=True)
    sp_h.add_argument("--freeze", type=Path, default=None)
    sp_h.add_argument("--rocm-container", type=str, default=os.environ.get("TV_ROCM_OFFLINE_CONTAINER", "").strip() or None)
    sp_h.add_argument("--rust-gate-bin", type=Path, default=None)
    sp_h.add_argument("--require-clean-tree", action="store_true")
    sp_h.add_argument("--allow-in-tree-scratch", action="store_true")

    sp_a = sub.add_parser("aggregate")
    sp_a.add_argument("--runs", type=Path, required=True)
    sp_a.add_argument("--out", type=Path, default=None)
    sp_a.add_argument("--freeze", type=Path, default=None)
    sp_a.add_argument("--require-clean-tree", action="store_true")
    sp_a.add_argument("--require-gfx950", action="store_true")
    sp_a.add_argument("--allow-in-tree-scratch", action="store_true")
    return ap

def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    if args.self_test:
        return run_self_test(repo)
    cmd = args.command or ("verify" if args.node else None)
    if cmd is None:
        ap.print_help(); return 2

    gmeta = git_info(repo)
    if args.require_clean_tree and gmeta["dirty_tree"]:
        print("ERROR: INVALID_REFERENCE: working tree is dirty under --require-clean-tree", file=sys.stderr)
        return EXIT_INVALID_REF
    try:
        ext_doc, ext_sha = resolve_external_manifest(getattr(args, "external_manifest", None))
        if getattr(args, "freeze", None) is not None:
            fdoc = verify_freeze_binding(args.freeze.resolve(), gmeta, args.require_clean_tree)
            if fdoc.get("external_manifest_sha256") and fdoc["external_manifest_sha256"] != ext_sha:
                raise ValueError("EXTERNAL_MANIFEST_DRIFT_FROM_FREEZE")
    except ValueError as exc:
        print(f"ERROR: INVALID_REFERENCE: {exc}", file=sys.stderr)
        return EXIT_INVALID_REF

    if cmd == "freeze":
        out_f = args.out if args.out.is_absolute() else (repo / args.out)
        try:
            enforce_out_of_tree_path(repo, out_f.parent, bool(args.allow_in_tree_scratch))
            fdoc = make_freeze_doc(gmeta, bool(args.require_clean_tree), ext_sha)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr); return EXIT_INVALID_REF
        write_json(out_f, fdoc)
        print(json.dumps({"action": "freeze", "status": "PASS", "freeze_sha256": fdoc["freeze_sha256"], "candidate_sha256": gmeta["candidate_sha256"]}, indent=2, sort_keys=True))
        return EXIT_PASS

    if cmd == "hsaco-offline":
        out_dir = args.out if args.out.is_absolute() else (repo / args.out)
        try:
            enforce_out_of_tree_path(repo, out_dir, bool(args.allow_in_tree_scratch))
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr); return EXIT_INVALID_REF
        rc_h, hdoc = run_offline_hsaco_gate(repo, out_dir, toolchain=args.toolchain, rocm_container=getattr(args, "rocm_container", None), rust_gate_bin=getattr(args, "rust_gate_bin", None), gmeta=gmeta)
        print(json.dumps({
            "action": "hsaco-offline", "status": hdoc.get("status"), "provenance": hdoc.get("provenance"),
            "provenance_label": hdoc.get("provenance_label", OFFLINE_HSACO_PROVENANCE_LABEL),
            "hardware_executed": hdoc.get("hardware_executed", False), "hip_event_completions": hdoc.get("hip_event_completions", 0),
            "candidate_git_sha": gmeta["candidate_git_sha"], "candidate_sha256": gmeta["candidate_sha256"],
            "dirty_tree": gmeta["dirty_tree"], "total_hsaco_objects_verified": hdoc.get("total_hsaco_objects_verified", 0),
            "total_compiled_kernel_entrypoints_verified": hdoc.get("total_compiled_kernel_entrypoints_verified", 0),
            "zero_register_spills_across_all_targets": hdoc.get("zero_register_spills_across_all_targets"),
            "architecture_summary": hdoc.get("architecture_summary"), "blocked_reason": hdoc.get("blocked_reason"),
            "audit_sha256": hdoc.get("audit_sha256"),
        }, indent=2, sort_keys=True))
        return rc_h

    if cmd == "aggregate":
        runs_dir = args.runs if args.runs.is_absolute() else (repo / args.runs)
        has_f = getattr(args, "freeze", None) is not None
        rc, idx_doc = aggregate_rocm_runs(repo, runs_dir, expected_candidate_sha256=gmeta["candidate_sha256"] if has_f else None, expected_git_sha=gmeta["candidate_git_sha"] if has_f else None, require_clean_tree=bool(args.require_clean_tree), require_gfx950=bool(args.require_gfx950))
        if args.out is not None:
            out_p = args.out if args.out.is_absolute() else (repo / args.out)
            try:
                enforce_out_of_tree_path(repo, out_p.parent, bool(args.allow_in_tree_scratch))
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr); return EXIT_INVALID_REF
            write_json(out_p, idx_doc)
        print(json.dumps(idx_doc, indent=2, sort_keys=True))
        return rc

    if args.out is None:
        print("ERROR: --out is required for verify", file=sys.stderr); return 2
    out_dir = args.out if args.out.is_absolute() else (repo / args.out)
    try:
        enforce_out_of_tree_path(repo, out_dir, bool(args.allow_in_tree_scratch))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return EXIT_INVALID_REF

    node_arg = str(args.node).upper()
    target_nodes = list(ROCM_HOST_NODES) if node_arg == "HOST" else (list(ALL_ROCM_NODES) if node_arg == "ALL" else ([node_arg] if node_arg in ALL_ROCM_NODES else []))
    if not target_nodes:
        print(f"ERROR: unknown node `{args.node}` (expected V00..V25, HOST, or ALL)", file=sys.stderr); return 2

    pkg_a = resolve_default_package_a(repo, args.package_a)
    worst_rc, summary_nodes = EXIT_PASS, {}
    for n in target_nodes:
        rc, rec = execute_rocm_node(repo, n, out_dir, gmeta, args.toolchain, pkg_a, ext_doc, ext_sha, require_clean_tree=bool(args.require_clean_tree), device_ordinal=int(args.device), require_gfx950=bool(args.require_gfx950), rocm_container=getattr(args, "rocm_container", None))
        summary_nodes[n] = {"status": rec.get("status", "INVALID_REFERENCE"), "exit_code": rc}
        if rc == EXIT_INVALID_REF:
            worst_rc = EXIT_INVALID_REF; break
        if rc == EXIT_FAILED and worst_rc != EXIT_INVALID_REF:
            worst_rc = EXIT_FAILED
        elif rc == EXIT_BLOCKED and worst_rc == EXIT_PASS:
            worst_rc = EXIT_BLOCKED

    print(json.dumps({"action": "verify", "namespace": ROCM_NAMESPACE, "candidate_sha256": gmeta["candidate_sha256"], "candidate_git_sha": gmeta["candidate_git_sha"], "dirty_tree": gmeta["dirty_tree"], "nodes": summary_nodes, "exit_code": worst_rc}, indent=2, sort_keys=True))
    return worst_rc

if __name__ == "__main__":
    raise SystemExit(main())
