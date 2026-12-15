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


def parse_node_raw_log(node: str, raw_log_text: str) -> tuple[list[str], list[str], int]:
    """Re-parse executed test/check IDs directly from a node's immutable raw log on disk."""
    if node == "V01":
        try:
            rep = json.loads(raw_log_text)
        except Exception:
            return [], ["gate_s0::invalid_json"], 0
        if not isinstance(rep, dict) or rep.get("gate") != "Gate_S0" or not isinstance(rep.get("checks"), list):
            return [], ["gate_s0::invalid_schema"], 0
        passed_s: set[str] = set()
        failed_s: set[str] = set()
        for chk in rep["checks"]:
            if not isinstance(chk, dict) or not isinstance(chk.get("name"), str):
                failed_s.add("gate_s0::malformed_check")
                continue
            (passed_s if chk.get("status") == "PASS" else failed_s).add(f"gate_s0::{chk['name']}")
        return sorted(passed_s), sorted(failed_s), len(passed_s) + len(failed_s)
    return parse_cargo_test_output(raw_log_text, "")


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


def _run_live_cuda_kernel_probe(required_gpus: int, require_nccl: bool) -> tuple[bool, str]:
    """Launch real SM70 PTX matmul kernel via libcuda.so.1 on >= required_gpus live NVIDIA GPUs."""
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
            ver = ctypes.c_int(0)
            comms = (ctypes.c_void_p * required_gpus)()
            devlist = (ctypes.c_int * required_gpus)(*range(required_gpus))
            if nccl.ncclGetVersion(ctypes.byref(ver)) != 0 or ver.value <= 0:
                return False, "LIVE_CUDA_PROBE_FAILED: ncclGetVersion failed"
            if nccl.ncclCommInitAll(comms, required_gpus, devlist) != 0:
                return False, "LIVE_CUDA_PROBE_FAILED: ncclCommInitAll failed"
            for i in range(required_gpus):
                if comms[i]:
                    nccl.ncclCommDestroy(ctypes.c_void_p(comms[i]))
            nccl_verified = True

        backend_tag = "cuda_multi_gpu" if require_nccl else "cuda"
        return True, (
            f"TV_LIVE_HARDWARE_EVIDENCE backend={backend_tag} execution_mode=LiveNvidiaGpu "
            f"device={json.dumps(' | '.join(names))} live_device_probe_ok=true live_kernel_launches={launches} "
            f"kernel_dispatches={launches} gpu_count={dev_count.value} "
            f"nccl_verified={'true' if nccl_verified else 'false'} numerical_max_abs_diff={max_diff:.6e}"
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
        if require_nccl and kv.get("nccl_verified") != "true":
            continue
        if math.isfinite(max_diff) and 0.0 <= max_diff <= 1e-2:
            return True, "OK"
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
        "schema": MANIFEST_SCHEMA_V1, "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"],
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
    return {"gate": "Gate_S0", "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks}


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
        exit_code, out, err, dt = run_cmd(cmd, repo)
        status, reason, passed_ids, failed_ids, matched_count = evaluate_cargo_test_status(exit_code, out, err)
        extra_out = ""
        if node == "V04":
            probe_ok, probe_line = _run_live_cuda_kernel_probe(required_gpus=1, require_nccl=False)
            extra_out = "\n" + probe_line
            if status == "PASS" and not probe_ok:
                status, reason, exit_code = "FAIL", "LIVE_CUDA_KERNEL_LAUNCH_FAILED", 1
        raw_log_text = out + extra_out + "\n--- STDERR ---\n" + err
        if status == "PASS" and node in ("V03", "V04"):
            ok_hw, hw_err = verify_live_hardware_evidence_in_log(node, raw_log_text, hw)
            if not ok_hw:
                status, reason, exit_code = "FAIL", hw_err, 1
    elif node == "V05":
        cmd1 = ["cargo", "test", "--locked", "-p", "tensvode-distributed-core", "-p", "tensvode-distributed-nccl", "--", "--show-output"]
        cmd2 = ["cargo", "test", "--locked", "-p", "tensvode-cuda-kernels", "cuda_resident_tp::tests::", "--", "--show-output"]
        cmd = cmd1 + ["&&"] + cmd2
        rc1, out1, err1, dt1 = run_cmd(cmd1, repo)
        rc2, out2, err2, dt2 = run_cmd(cmd2, repo)
        dt = dt1 + dt2
        st1, why1, _, _, cnt1 = evaluate_cargo_test_status(rc1, out1, err1)
        st2, why2, _, _, cnt2 = evaluate_cargo_test_status(rc2, out2, err2)
        probe_ok, probe_line = _run_live_cuda_kernel_probe(required_gpus=2, require_nccl=True)
        combined_out, combined_err = out1 + "\n" + out2 + "\n" + probe_line, err1 + "\n" + err2
        raw_log_text = combined_out + "\n--- STDERR ---\n" + combined_err
        passed_ids, failed_ids, matched_count = parse_cargo_test_output(combined_out, combined_err)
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

    raw_bytes = raw_log_text.encode("utf-8")
    raw_log_path.write_bytes(raw_bytes)
    receipt = {
        "schema": RECEIPT_SCHEMA_V1, "run_id": run_id, "node": node, "status": status, "reason": reason,
        "git_commit_sha": g["git_commit_sha"], "git_tree_sha": g["git_tree_sha"],
        "rustc_version": tc["rustc_version"], "cargo_version": tc["cargo_version"],
        "hardware_probe": hw, "command": cmd, "exit_code": exit_code, "matched_test_count": matched_count,
        "executed_unique_test_ids": passed_ids, "failed_test_ids": failed_ids,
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

    node_states: dict[str, str] = {}
    per_node_verified_passed: dict[str, set[str]] = {}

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
            log_passed, log_failed, log_executed = parse_node_raw_log(node, raw_text)
            if log_failed:
                _fail(node, f"{node}:RAW_LOG_HAS_FAILED_TESTS")
                continue
            rec_ids = rec.get("executed_unique_test_ids")
            if int(rec.get("matched_test_count", 0)) <= 0 or log_executed <= 0 or not log_passed or not isinstance(rec_ids, list) or not rec_ids:
                _fail(node, f"{node}:ZERO_MATCHED_TESTS")
                continue
            log_set, rec_set = set(log_passed), set(rec_ids)
            if rec_set != log_set:
                _fail(node, f"{node}:RECEIPT_RAW_LOG_TEST_SET_MISMATCH")
                per_node_verified_passed[node] = log_set & rec_set
                continue
            ok_hw, hw_err = verify_live_hardware_evidence_in_log(node, raw_text, rec.get("hardware_probe", {}))
            if not ok_hw:
                _fail(node, hw_err)
                continue
            per_node_verified_passed[node] = log_set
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
        if not isinstance(chk, dict) or "designated_node" not in chk or "fully_qualified_test_id" not in chk:
            continue
        dnode, fq_id = chk["designated_node"], chk["fully_qualified_test_id"]
        node_passed = per_node_verified_passed.get(dnode, set())
        if fq_id not in node_passed:
            scoped = f"{dnode}::{fq_id}"
            missing_tests.append(scoped)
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


def _format_synthetic_raw_log(node: str, status: str, test_ids: list[str], extra_lines: list[str] | None = None) -> bytes:
    if node == "V01":
        checks = [{"name": t.removeprefix("gate_s0::"), "status": "PASS" if status == "PASS" else "FAIL", "sec": 0.01, "detail": "ok"} for t in test_ids]
        return (json.dumps({"gate": "Gate_S0", "status": status, "checks": checks}, indent=2, sort_keys=True) + "\n").encode("utf-8")
    lines = (
        [f"running {len(test_ids)} tests", *[f"test {t} ... ok" for t in test_ids], f"test result: ok. {len(test_ids)} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"]
        if status == "PASS"
        else [f"{status}: node={node}"]
    )
    if extra_lines:
        lines.extend(extra_lines)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_synthetic_receipt(
    run_dir: Path, node: str, manifest: dict[str, Any], status: str, test_ids: list[str],
    commit_override: str | None = None, tree_override: str | None = None,
    hw_override: dict[str, Any] | None = None, extra_log_lines: list[str] | None = None,
    json_test_ids_override: list[str] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"{node}.log"
    log_path, receipt_path = run_dir / log_name, run_dir / f"{node}_receipt.json"
    if log_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing immutable receipt: {receipt_path}")
    log_bytes = _format_synthetic_raw_log(node, status, test_ids, extra_log_lines)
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
        "schema": RECEIPT_SCHEMA_V1, "run_id": run_dir.name, "node": node, "status": status,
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
    json_test_ids_override: list[str] | None = None,
) -> None:
    for name in (f"{node}.log", f"{node}_receipt.json"):
        (run_dir / name).unlink(missing_ok=True)
    _write_synthetic_receipt(
        run_dir, node, manifest, status, test_ids,
        hw_override=hw_override, extra_log_lines=extra_log_lines, json_test_ids_override=json_test_ids_override,
    )


def run_self_test_gating(repo: Path) -> int:
    """Self-test suite covering TV-16 strict per-node FQ binding, raw-log re-parsing, and real HW gating."""
    with tempfile.TemporaryDirectory(prefix="tv_gating_selftest_") as tmp:
        root = Path(tmp)
        manifest = freeze_manifest(repo, root / "manifest.json")
        assert manifest["schema"] == MANIFEST_SCHEMA_V1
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
            "live_device_probe_ok=true live_kernel_launches=1 kernel_dispatches=1 gpu_count=1 nccl_verified=false numerical_max_abs_diff=0.000000e0"
        ]
        cuda_2gpu_hw = {
            "platform": "linux", "cuda_gpu_count": 2, "cuda_gpu_names": ["NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"],
            "cuda_gpu_compute_caps": ["9.0", "9.0"], "nccl_available": True, "cuda_live_available": True,
            "cuda_multi_gpu_available": True, "cuda_host_ready": True,
        }
        cuda_2gpu_ev = [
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

        # 8) NEGATIVE: 1-GPU rejected for V05 multi-GPU; 2-GPU without NCCL or without live 2-GPU evidence rejected!
        for name, hw_ov, ev_ov, exp_err in (
            ("v05_1gpu", cuda_1gpu_hw, cuda_2gpu_ev, "V05:MULTI_GPU_PASS_WITHOUT_2_GPUS_AND_NCCL"),
            ("v05_nonccl", {**cuda_2gpu_hw, "nccl_available": False}, cuda_2gpu_ev, "V05:MULTI_GPU_PASS_WITHOUT_2_GPUS_AND_NCCL"),
            ("v05_nolive", cuda_2gpu_hw, cuda_1gpu_ev, "V05:NO_LIVE_MULTI_GPU_CUDA_EXECUTION"),
        ):
            rd = root / "runs" / name
            _clone_run_dir(run_hw, rd)
            _rewrite_node(rd, "V05", manifest, "PASS", v05_ids, hw_override=hw_ov, extra_log_lines=ev_ov)
            res = verify_release_eligibility(manifest, rd, "cuda_multi_gpu_compose")
            assert not res["approved"] and exp_err in res["errors"]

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

    print(json.dumps({
        "self_test": "PASS", "checks_passed": 24,
        "verified_cases": [
            "T-A1.01-pos", "T-A1.01-neg", "T-B2.10-pos", "T-B2.10-neg",
            "TV-16-cross-node-backfill-rejected", "TV-16-short-name-mismatch-rejected",
            "TV-16-raw-log-tamper-and-forged-json-rejected", "TV-16-cuda-0gpu-and-host-only-rejected",
            "TV-16-v05-1gpu-and-no-nccl-rejected", "TV-16-metal-nil-device-and-host-only-rejected",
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
