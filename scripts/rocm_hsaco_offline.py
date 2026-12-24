#!/usr/bin/env python3
"""Offline GPU-less Real-ROCm-Compiler `.hsaco` Verification Suite (`gfx942` / `gfx1201` / `gfx1151`).

Compiles all 5 production HIP modules (`38` unique `extern "C" __global__` kernels) across CDNA 3
(`gfx942`, Wave64), RDNA 4 (`gfx1201`, Wave32), and Strix Halo (`gfx1151`, Wave32) using BOTH:
  1. Real Rust `tensvode-backend-rocm` dynamically `dlopen`ing real `libhiprtc.so` (`hiprtcCompileProgram`),
  2. Real `/opt/rocm/bin/hipcc --genco -O3 -Wall -Wextra -Werror` + `clang-offload-bundler --unbundle`,
then inspects every emitted `.hsaco` (`30` ELF64 `EM_AMDGPU` objects / `228` compiled kernel entry points)
via `llvm-readelf -h -s -n` and `llvm-objdump -d` to verify target `EF_AMDGPU_MACH` flags, exported
kernel & `.kd` descriptor symbols, wavefront sizes (`64` vs `32`), VGPR/SGPR/LDS budgets, and zero
register spills (`vgpr_spill_count == 0 && sgpr_spill_count == 0`), plus mandatory negative controls.

Strictly stamps provenance as `offline_real_rocm_compiler_hsaco_verified` (`Offline Real-ROCm-Compiler
HSACO Verified`) with `hardware_executed = false` and `hip_event_completions = 0` per Anti-Fake-Green Gate 6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rocm_verify_oracles import (  # noqa: E402
    EXIT_BLOCKED, EXIT_FAILED, EXIT_PASS, canonical_sha256, load_json_strict, sanitize_host_text, sha256_bytes,
)

OFFLINE_HSACO_SCHEMA = "tv.rocm-offline-hsaco-audit/v1"
OFFLINE_HSACO_PROVENANCE = "offline_real_rocm_compiler_hsaco_verified"
OFFLINE_HSACO_PROVENANCE_LABEL = "Offline Real-ROCm-Compiler HSACO Verified"
TARGET_ARCH_SPECS: dict[str, dict[str, Any]] = {
    "gfx942": {"ef_mach": 0x4C, "wavefront_size": 64, "max_vgpr": 256, "max_sgpr": 106, "max_lds": 65536},
    "gfx1201": {"ef_mach": 0x4E, "wavefront_size": 32, "max_vgpr": 256, "max_sgpr": 128, "max_lds": 65536},
    "gfx1151": {"ef_mach": 0x4A, "wavefront_size": 32, "max_vgpr": 256, "max_sgpr": 128, "max_lds": 65536},
}
DEFAULT_OFFLINE_ARCHES: tuple[str, ...] = ("gfx942", "gfx1201", "gfx1151")
EXPECTED_TOTAL_MODULES = 5
EXPECTED_UNIQUE_KERNELS = 38


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int, str, str, float]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=merged_env, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def resolve_rocm_compiler_tools(rocm_root: Path | None = None) -> tuple[bool, dict[str, str], str | None]:
    root = (rocm_root or Path(os.environ.get("ROCM_PATH", "/opt/rocm"))).resolve()
    hipcc = root / "bin" / "hipcc"
    readelf = root / "llvm" / "bin" / "llvm-readelf"
    objdump = root / "llvm" / "bin" / "llvm-objdump"
    bundler = root / "llvm" / "bin" / "clang-offload-bundler"
    hiprtc = None
    for cand in (
        os.environ.get("TV_ROCM_HIPRTC_LIB", "").strip(),
        str(root / "lib" / "libhiprtc.so.7"),
        str(root / "lib" / "libhiprtc.so.6"),
        str(root / "lib" / "libhiprtc.so"),
    ):
        if cand and Path(cand).is_file():
            hiprtc = str(Path(cand).resolve())
            break
    missing = [
        name for name, ok in (
            ("hipcc", hipcc.is_file()),
            ("libhiprtc.so", hiprtc is not None),
            ("llvm-readelf", readelf.is_file()),
            ("llvm-objdump", objdump.is_file()),
            ("clang-offload-bundler", bundler.is_file()),
        ) if not ok
    ]
    if missing:
        return False, {}, f"ROCM_OFFLINE_COMPILER_TOOLS_ABSENT:{','.join(missing)}"
    return True, {
        "rocm_root": str(root),
        "hipcc": str(hipcc),
        "libhiprtc": str(hiprtc),
        "llvm_readelf": str(readelf),
        "llvm_objdump": str(objdump),
        "clang_offload_bundler": str(bundler),
    }, None


def parse_amdgpu_metadata_kernels(readelf_notes: str) -> tuple[str, dict[str, dict[str, Any]]]:
    target_m = re.search(r"amdhsa\.target:\s+(\S+)", readelf_notes)
    target = target_m.group(1).strip() if target_m else ""
    kernels: dict[str, dict[str, Any]] = {}
    if "amdhsa.kernels:" not in readelf_notes:
        return target, kernels
    body = readelf_notes.split("amdhsa.kernels:", 1)[1]
    if "amdhsa.target:" in body:
        body = body.split("amdhsa.target:", 1)[0]
    entries = re.split(r"\n\s*-\s+\.", "\n" + body)
    for raw_ent in entries[1:]:
        ent = "." + raw_ent
        get_int = lambda key, d=0: int(m.group(1)) if (m := re.search(rf"\.{key}:\s+(\d+)", ent)) else d
        get_str = lambda key: m.group(1).strip() if (m := re.search(rf"\.{key}:\s+(\S+)", ent)) else ""
        get_bool = lambda key: (m.group(1).strip().lower() == "true") if (m := re.search(rf"\.{key}:\s+(true|false)", ent, re.I)) else False
        kname = get_str("name")
        if kname:
            kernels[kname] = {
                "name": kname,
                "symbol": get_str("symbol"),
                "wavefront_size": get_int("wavefront_size"),
                "vgpr_count": get_int("vgpr_count"),
                "agpr_count": get_int("agpr_count"),
                "sgpr_count": get_int("sgpr_count"),
                "lds_bytes": get_int("group_segment_fixed_size"),
                "private_segment_bytes": get_int("private_segment_fixed_size"),
                "vgpr_spill_count": get_int("vgpr_spill_count"),
                "sgpr_spill_count": get_int("sgpr_spill_count"),
                "max_flat_workgroup_size": get_int("max_flat_workgroup_size"),
                "uses_dynamic_stack": get_bool("uses_dynamic_stack"),
            }
    return target, kernels


def audit_single_hsaco_binary(
    hsaco_path: Path,
    arch: str,
    compiler_kind: str,
    expected_kernels: list[str],
    tools: dict[str, str],
) -> tuple[bool, dict[str, Any], str | None]:
    spec = TARGET_ARCH_SPECS[arch]
    raw = hsaco_path.read_bytes()
    if len(raw) < 64 or raw[:4] != b"\x7fELF":
        return False, {}, f"{hsaco_path.name}:not_elf64"
    e_machine = int.from_bytes(raw[18:20], "little")
    e_flags = int.from_bytes(raw[48:52], "little")
    ef_mach = e_flags & 0xFF
    if e_machine != 0xE0 or ef_mach != spec["ef_mach"]:
        return False, {}, f"{hsaco_path.name}:elf_mach_mismatch:e_machine=0x{e_machine:x}:ef_mach=0x{ef_mach:02x}:expected=0x{spec['ef_mach']:02x}"

    rc_r, out_r, err_r, _ = _run([tools["llvm_readelf"], "-h", "-s", "-n", str(hsaco_path)])
    if rc_r != 0:
        return False, {}, f"{hsaco_path.name}:llvm_readelf_failed:{(err_r or out_r)[-160:]}"
    if "Machine:" not in out_r or "EM_AMDGPU" not in out_r or arch not in out_r:
        return False, {}, f"{hsaco_path.name}:readelf_header_missing_amdgpu_or_{arch}"

    target_triple, meta_kernels = parse_amdgpu_metadata_kernels(out_r)
    if target_triple != f"amdgcn-amd-amdhsa--{arch}":
        return False, {}, f"{hsaco_path.name}:metadata_target_mismatch:{target_triple}"

    rc_d, out_d, err_d, _ = _run([tools["llvm_objdump"], "-d", str(hsaco_path)])
    if rc_d != 0:
        return False, {}, f"{hsaco_path.name}:llvm_objdump_failed:{(err_d or out_d)[-160:]}"
    if "s_endpgm" not in out_d:
        return False, {}, f"{hsaco_path.name}:objdump_missing_s_endpgm_isa"

    per_kernel: list[dict[str, Any]] = []
    for kname in expected_kernels:
        if not re.search(rf"\bFUNC\s+GLOBAL\s+\S+\s+\d+\s+{re.escape(kname)}\b", out_r):
            return False, {}, f"{hsaco_path.name}:missing_func_symbol:{kname}"
        if not re.search(rf"\b64\s+OBJECT\s+GLOBAL\s+\S+\s+\d+\s+{re.escape(kname)}\.kd\b", out_r):
            return False, {}, f"{hsaco_path.name}:missing_64b_kd_symbol:{kname}.kd"
        if f"<{kname}>:" not in out_d:
            return False, {}, f"{hsaco_path.name}:missing_disassembly_entry:<{kname}>:"
        mk = meta_kernels.get(kname)
        if mk is None:
            return False, {}, f"{hsaco_path.name}:missing_amdhsa_kernel_metadata:{kname}"
        if mk["symbol"] != f"{kname}.kd":
            return False, {}, f"{hsaco_path.name}:{kname}:bad_kd_symbol:{mk['symbol']}"
        if mk["wavefront_size"] != spec["wavefront_size"]:
            return False, {}, f"{hsaco_path.name}:{kname}:wavefront={mk['wavefront_size']}!=expected_{spec['wavefront_size']}"
        if mk["vgpr_spill_count"] != 0 or mk["sgpr_spill_count"] != 0:
            return False, {}, f"{hsaco_path.name}:{kname}:register_spill_detected:vgpr_spill={mk['vgpr_spill_count']}:sgpr_spill={mk['sgpr_spill_count']}"
        if mk["uses_dynamic_stack"]:
            return False, {}, f"{hsaco_path.name}:{kname}:unexpected_dynamic_stack"
        if not (0 < mk["vgpr_count"] <= spec["max_vgpr"]):
            return False, {}, f"{hsaco_path.name}:{kname}:vgpr_out_of_budget:{mk['vgpr_count']}"
        if not (0 < mk["sgpr_count"] <= spec["max_sgpr"]):
            return False, {}, f"{hsaco_path.name}:{kname}:sgpr_out_of_budget:{mk['sgpr_count']}"
        if mk["lds_bytes"] > spec["max_lds"]:
            return False, {}, f"{hsaco_path.name}:{kname}:lds_out_of_budget:{mk['lds_bytes']}"
        per_kernel.append(mk)

    return True, {
        "compiler": compiler_kind,
        "arch_tag": arch,
        "hsaco_file": hsaco_path.name,
        "hsaco_sha256": sha256_bytes(raw),
        "hsaco_bytes": len(raw),
        "e_flags": f"0x{e_flags:x}",
        "ef_amdgpu_mach": f"0x{ef_mach:02x}",
        "amdhsa_target": target_triple,
        "wavefront_size": spec["wavefront_size"],
        "kernel_count": len(per_kernel),
        "max_vgpr": max(k["vgpr_count"] for k in per_kernel),
        "max_sgpr": max(k["sgpr_count"] for k in per_kernel),
        "max_lds_bytes": max(k["lds_bytes"] for k in per_kernel),
        "total_vgpr_spills": sum(k["vgpr_spill_count"] for k in per_kernel),
        "total_sgpr_spills": sum(k["sgpr_spill_count"] for k in per_kernel),
        "kernels": per_kernel,
    }, None


def run_in_environment_hsaco_verification(
    repo: Path,
    out_dir: Path,
    rust_gate_bin: Path,
    arches: tuple[str, ...] = DEFAULT_OFFLINE_ARCHES,
    rocm_root: Path | None = None,
    gmeta: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    ready, tools, err_msg = resolve_rocm_compiler_tools(rocm_root)
    if not ready:
        return EXIT_BLOCKED, {
            "schema": OFFLINE_HSACO_SCHEMA,
            "status": "NOT_EXECUTED",
            "provenance": OFFLINE_HSACO_PROVENANCE,
            "provenance_label": OFFLINE_HSACO_PROVENANCE_LABEL,
            "hardware_executed": False,
            "hip_event_completions": 0,
            "blocked_reason": err_msg,
        }
    if not rust_gate_bin.is_file():
        return EXIT_FAILED, {
            "schema": OFFLINE_HSACO_SCHEMA,
            "status": "FAILED",
            "provenance": OFFLINE_HSACO_PROVENANCE,
            "hardware_executed": False,
            "hip_event_completions": 0,
            "error": f"RUST_GATE_BINARY_NOT_FOUND:{rust_gate_bin.name}",
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    hsaco_dir = out_dir / "hsaco_objects"
    hsaco_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    rec_case = lambda cid, pol, ok, dt_ms, rc_exp=0, rc_obs=0, reason=None: cases.append({
        "case_id": cid, "polarity": pol, "status": "PASS" if ok else "FAILED",
        "expected_exit_code": rc_exp, "observed_exit_code": rc_obs,
        "elapsed_ms": max(0, int(dt_ms)),
        "failure_reason": sanitize_host_text(reason)[:512] if reason else None,
    })

    # 0. Verify zero hard link on Rust binary (`dlopen` proof)
    rc_ldd, out_ldd, _, dt_ldd = _run(["ldd", str(rust_gate_bin)])
    no_hard_link = (rc_ldd == 0) and ("amdhip64" not in out_ldd) and ("hiprtc" not in out_ldd)
    rec_case("hsaco_offline::rust_binary_zero_hard_hip_link_pos", "pos", no_hard_link, dt_ldd * 1000, 0, 0 if no_hard_link else 1)

    # 1. Path A: Real Rust `DynamicHipRtc` dlopen(`libhiprtc.so`) across all 5 modules x 3 arches + 2 neg controls
    rc_rtc, out_rtc, err_rtc, dt_rtc = _run(
        [str(rust_gate_bin), "--out-dir", str(hsaco_dir), "--arches", ",".join(arches)],
        env={"TV_ROCM_HIPRTC_LIB": tools["libhiprtc"]},
    )
    rtc_rep_path = hsaco_dir / "hiprtc_offline_report.json"
    mod_man_path = hsaco_dir / "modules_manifest.json"
    rtc_ok = (rc_rtc == 0) and rtc_rep_path.is_file() and mod_man_path.is_file()
    rtc_doc = load_json_strict(rtc_rep_path) if rtc_ok else {}
    man_doc = load_json_strict(mod_man_path) if mod_man_path.is_file() else {}
    rtc_ok = (
        rtc_ok
        and rtc_doc.get("status") == "PASS"
        and rtc_doc.get("provenance") == OFFLINE_HSACO_PROVENANCE
        and rtc_doc.get("hardware_executed") is False
        and rtc_doc.get("hip_event_completions") == 0
        and rtc_doc.get("modules_count") == EXPECTED_TOTAL_MODULES
        and rtc_doc.get("unique_kernels_per_arch") == EXPECTED_UNIQUE_KERNELS
        and rtc_doc.get("total_compiled_kernel_entrypoints") == EXPECTED_UNIQUE_KERNELS * len(arches)
        and rtc_doc.get("neg_undefined_intrinsic_rejected") is True
        and rtc_doc.get("neg_invalid_arch_gfx0000_rejected") is True
    )
    rec_case(
        "hsaco_offline::rust_dlopen_real_libhiprtc_3arch_38kernels_and_neg_controls",
        "both", rtc_ok, dt_rtc * 1000, 0, rc_rtc, None if rtc_ok else (err_rtc or out_rtc)[-320:],
    )

    # 2. Path B: Real `hipcc --genco -O3 -Wall -Wextra -Werror` across all 5 modules x 3 arches + unbundling
    modules = man_doc.get("modules", [])
    audited_objects: list[dict[str, Any]] = []
    for mod in modules:
        mlabel = str(mod["module_label"])
        knames = [str(k) for k in mod["kernel_names"]]
        hip_src = hsaco_dir / str(mod["source_file"])
        for arch in arches:
            # Audit Path A (`libhiprtc.so`) `.hsaco`
            rtc_hsaco = hsaco_dir / f"{mlabel}__{arch}__hiprtc.hsaco"
            t_a0 = time.monotonic()
            ok_a, rep_a, err_a = (
                audit_single_hsaco_binary(rtc_hsaco, arch, "libhiprtc", knames, tools)
                if rtc_hsaco.is_file() else (False, {}, f"missing_{rtc_hsaco.name}")
            )
            if ok_a:
                audited_objects.append({"module_label": mlabel, **rep_a})
            rec_case(
                f"hsaco_offline::hiprtc_elf_isa_0spill::{mlabel}::{arch}",
                "pos", ok_a, (time.monotonic() - t_a0) * 1000, 0, 0 if ok_a else 1, err_a,
            )

            # Compile & Audit Path B (`hipcc --genco -O3 -Wall -Wextra -Werror`) `.hsaco`
            bundle_out = hsaco_dir / f"{mlabel}__{arch}__hipcc.bundle.hsaco"
            raw_hsaco = hsaco_dir / f"{mlabel}__{arch}__hipcc.hsaco"
            rc_hc, out_hc, err_hc, dt_hc = _run([
                tools["hipcc"], "--genco", "-O3", "-Wall", "-Wextra", "-Werror",
                f"--offload-arch={arch}", str(hip_src), "-o", str(bundle_out),
            ])
            if rc_hc != 0 or not bundle_out.is_file():
                rec_case(
                    f"hsaco_offline::hipcc_genco_elf_isa_0spill::{mlabel}::{arch}",
                    "pos", False, dt_hc * 1000, 0, rc_hc or 1, (err_hc or out_hc)[-320:],
                )
                continue
            b_head = bundle_out.read_bytes()[:24]
            if b_head.startswith(b"\x7fELF"):
                shutil.copyfile(bundle_out, raw_hsaco)
                rc_ub, err_ub = 0, ""
            else:
                rc_ub, _, err_ub, _ = _run([
                    tools["clang_offload_bundler"], "--type=o", "--unbundle",
                    f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
                    f"--input={bundle_out}", f"--output={raw_hsaco}",
                ])
            if rc_ub != 0 or not raw_hsaco.is_file():
                rec_case(
                    f"hsaco_offline::hipcc_genco_elf_isa_0spill::{mlabel}::{arch}",
                    "pos", False, dt_hc * 1000, 0, rc_ub or 1, f"unbundle_failed:{err_ub[-200:]}",
                )
                continue
            ok_b, rep_b, err_b = audit_single_hsaco_binary(raw_hsaco, arch, "hipcc_genco", knames, tools)
            if ok_b:
                audited_objects.append({"module_label": mlabel, **rep_b})
            rec_case(
                f"hsaco_offline::hipcc_genco_elf_isa_0spill::{mlabel}::{arch}",
                "pos", ok_b, dt_hc * 1000, 0, 0 if ok_b else 1, err_b,
            )

    # 3. Mandatory `hipcc --genco` Negative Controls + ELF Cross-Arch Tamper Negative Control
    with tempfile.TemporaryDirectory(prefix="tv_hipcc_neg_") as tmp_neg:
        tdir = Path(tmp_neg)
        bad_hip = tdir / "neg_broken.hip"
        bad_hip.write_text(
            'extern "C" __global__ void tv_neg_bad(float* p) { p[0] = __tv_undefined_rocm_builtin_xyz(1.0f) }\n',
            encoding="utf-8",
        )
        rc_nb, _, _, dt_nb = _run([
            tools["hipcc"], "--genco", "-O3", f"--offload-arch={arches[0]}",
            str(bad_hip), "-o", str(tdir / "bad.hsaco"),
        ])
        rec_case("hsaco_offline::hipcc_rejects_undefined_intrinsic_and_syntax_neg", "neg", rc_nb != 0, dt_nb * 1000, 1, rc_nb if rc_nb != 0 else 0)

        good_hip = tdir / "neg_arch_probe.hip"
        good_hip.write_text('extern "C" __global__ void tv_probe(float* p) { p[0] = 1.0f; }\n', encoding="utf-8")
        rc_na, _, _, dt_na = _run([
            tools["hipcc"], "--genco", "-O3", "--offload-arch=gfx0000",
            str(good_hip), "-o", str(tdir / "bad_arch.hsaco"),
        ])
        rec_case("hsaco_offline::hipcc_rejects_invalid_offload_arch_gfx0000_neg", "neg", rc_na != 0, dt_na * 1000, 1, rc_na if rc_na != 0 else 0)

        sample_942 = hsaco_dir / "tv_rocm_dense_v1__gfx942__hiprtc.hsaco"
        if sample_942.is_file():
            tampered = bytearray(sample_942.read_bytes())
            tampered[48] = 0x4E  # mutate EF_AMDGPU_MACH from gfx942 (0x4c) to gfx1201 (0x4e)
            t_path = tdir / "tampered_mach.hsaco"
            t_path.write_bytes(bytes(tampered))
            ok_t, _, _ = audit_single_hsaco_binary(t_path, "gfx942", "libhiprtc", ["tv_rocm_self_test_fma_f32"], tools)
            rec_case("hsaco_offline::elf_ef_amdgpu_mach_tamper_rejected_neg", "neg", not ok_t, 2, 1, 1 if not ok_t else 0)

    rc_ver, out_ver, _, _ = _run([tools["hipcc"], "--version"])
    hipcc_ver_line = out_ver.splitlines()[0].strip() if (rc_ver == 0 and out_ver.strip()) else "unknown"
    clang_ver_line = out_ver.splitlines()[1].strip() if (rc_ver == 0 and len(out_ver.splitlines()) > 1) else ""

    arch_rollup: dict[str, dict[str, Any]] = {}
    for arch in arches:
        sub = [o for o in audited_objects if o["arch_tag"] == arch]
        arch_rollup[arch] = {
            "wavefront_size": TARGET_ARCH_SPECS[arch]["wavefront_size"],
            "ef_amdgpu_mach": f"0x{TARGET_ARCH_SPECS[arch]['ef_mach']:02x}",
            "hsaco_files_verified": len(sub),
            "compiled_kernel_entrypoints_verified": sum(o["kernel_count"] for o in sub),
            "max_vgpr_across_all_38_kernels": max((o["max_vgpr"] for o in sub), default=0),
            "max_sgpr_across_all_38_kernels": max((o["max_sgpr"] for o in sub), default=0),
            "max_lds_bytes_across_all_38_kernels": max((o["max_lds_bytes"] for o in sub), default=0),
            "total_vgpr_spills": sum(o["total_vgpr_spills"] for o in sub),
            "total_sgpr_spills": sum(o["total_sgpr_spills"] for o in sub),
        }

    expected_hsaco_count = EXPECTED_TOTAL_MODULES * len(arches) * 2
    expected_entrypoints = EXPECTED_UNIQUE_KERNELS * len(arches) * 2
    all_ok = (
        all(c["status"] == "PASS" for c in cases)
        and len(audited_objects) == expected_hsaco_count
        and sum(o["kernel_count"] for o in audited_objects) == expected_entrypoints
        and all(v["total_vgpr_spills"] == 0 and v["total_sgpr_spills"] == 0 for v in arch_rollup.values())
    )
    status = "PASS" if all_ok else "FAILED"
    body: dict[str, Any] = {
        "schema": OFFLINE_HSACO_SCHEMA,
        "status": status,
        "provenance": OFFLINE_HSACO_PROVENANCE,
        "provenance_label": OFFLINE_HSACO_PROVENANCE_LABEL,
        "hardware_executed": False,
        "hip_event_completions": 0,
        "hipcc_version": hipcc_ver_line,
        "clang_version": clang_ver_line,
        "hiprtc_version": str(rtc_doc.get("hiprtc_version", "unknown")),
        "architectures": list(arches),
        "modules_verified": EXPECTED_TOTAL_MODULES,
        "unique_kernels_per_arch": EXPECTED_UNIQUE_KERNELS,
        "compilers_verified": ["rust_dlopen_libhiprtc", "hipcc_genco_O3"],
        "total_hsaco_objects_verified": len(audited_objects),
        "total_compiled_kernel_entrypoints_verified": sum(o["kernel_count"] for o in audited_objects),
        "zero_register_spills_across_all_targets": all(
            v["total_vgpr_spills"] == 0 and v["total_sgpr_spills"] == 0 for v in arch_rollup.values()
        ),
        "architecture_summary": arch_rollup,
        "cases": cases,
        "objects": audited_objects,
        "generated_at_unix": int(time.time()),
    }
    if gmeta:
        body.update({
            "candidate_git_sha": gmeta.get("candidate_git_sha"),
            "git_tree_sha": gmeta.get("git_tree_sha"),
            "candidate_sha256": gmeta.get("candidate_sha256"),
            "dirty_tree": gmeta.get("dirty_tree"),
        })
    sealed = {**body, "audit_sha256": canonical_sha256(body)}
    (out_dir / "rocm_offline_hsaco_audit.json").write_text(
        json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return (EXIT_PASS if all_ok else EXIT_FAILED), sealed


def run_offline_hsaco_gate(
    repo: Path,
    out_dir: Path,
    toolchain: str = "1.100.1",
    rocm_container: str | None = None,
    rust_gate_bin: Path | None = None,
    arches: tuple[str, ...] = DEFAULT_OFFLINE_ARCHES,
    gmeta: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Runs the 3-arch offline `.hsaco` gate either natively (`/opt/rocm`) or via `--rocm-container`."""
    repo = repo.resolve()
    out_dir = out_dir.resolve()
    ready_native, _, native_reason = resolve_rocm_compiler_tools()

    if rust_gate_bin is None and (ready_native or rocm_container):
        cargo_cmd = ["cargo", f"+{toolchain}"] if toolchain else ["cargo"]
        rc_b, out_b, err_b, _ = _run(
            [*cargo_cmd, "build", "--locked", "-p", "tensvode-backend-rocm", "--example", "rocm_offline_hsaco_gate", "--no-default-features"],
            cwd=repo,
            env={"CARGO_BUILD_JOBS": "6"},
        )
        cand_bin = repo / "target" / "debug" / "examples" / "rocm_offline_hsaco_gate"
        if rc_b != 0 or not cand_bin.is_file():
            return EXIT_FAILED, {
                "schema": OFFLINE_HSACO_SCHEMA, "status": "FAILED", "provenance": OFFLINE_HSACO_PROVENANCE,
                "hardware_executed": False, "hip_event_completions": 0,
                "error": f"CARGO_BUILD_OFFLINE_GATE_FAILED:{sanitize_host_text((err_b or out_b)[-300:])}",
            }
        rust_gate_bin = cand_bin

    if ready_native and rust_gate_bin is not None:
        return run_in_environment_hsaco_verification(repo, out_dir, rust_gate_bin, arches=arches, gmeta=gmeta)

    if rocm_container and rust_gate_bin is not None:
        rt = shutil.which("docker") or shutil.which("podman")
        if not rt:
            return EXIT_BLOCKED, {
                "schema": OFFLINE_HSACO_SCHEMA, "status": "NOT_EXECUTED", "provenance": OFFLINE_HSACO_PROVENANCE,
                "provenance_label": OFFLINE_HSACO_PROVENANCE_LABEL, "hardware_executed": False,
                "hip_event_completions": 0, "blocked_reason": "CONTAINER_RUNTIME_DOCKER_OR_PODMAN_NOT_FOUND",
            }
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            rt, "run", "--rm",
            "-v", f"{repo}:/work/repo:ro",
            "-v", f"{rust_gate_bin.resolve()}:/work/rocm_offline_hsaco_gate:ro",
            "-v", f"{out_dir}:/work/out:rw",
            rocm_container,
            "python3", "/work/repo/scripts/rocm_hsaco_offline.py",
            "--in-container",
            "--repo", "/work/repo",
            "--rust-gate-bin", "/work/rocm_offline_hsaco_gate",
            "--out", "/work/out",
            "--arches", ",".join(arches),
        ]
        rc_c, out_c, err_c, _ = _run(cmd, cwd=repo)
        audit_file = out_dir / "rocm_offline_hsaco_audit.json"
        if audit_file.is_file():
            doc = load_json_strict(audit_file)
            if gmeta:
                body = {k: v for k, v in doc.items() if k != "audit_sha256"}
                body.update({
                    "candidate_git_sha": gmeta.get("candidate_git_sha"),
                    "git_tree_sha": gmeta.get("git_tree_sha"),
                    "candidate_sha256": gmeta.get("candidate_sha256"),
                    "dirty_tree": gmeta.get("dirty_tree"),
                })
                doc = {**body, "audit_sha256": canonical_sha256(body)}
                audit_file.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return (EXIT_PASS if rc_c == 0 and doc.get("status") == "PASS" else EXIT_FAILED), doc
        return EXIT_FAILED, {
            "schema": OFFLINE_HSACO_SCHEMA, "status": "FAILED", "provenance": OFFLINE_HSACO_PROVENANCE,
            "hardware_executed": False, "hip_event_completions": 0,
            "error": f"CONTAINER_HSACO_RUN_FAILED:rc={rc_c}:{sanitize_host_text((err_c or out_c)[-320:])}",
        }

    return EXIT_BLOCKED, {
        "schema": OFFLINE_HSACO_SCHEMA,
        "status": "NOT_EXECUTED",
        "provenance": OFFLINE_HSACO_PROVENANCE,
        "provenance_label": OFFLINE_HSACO_PROVENANCE_LABEL,
        "hardware_executed": False,
        "hip_event_completions": 0,
        "blocked_reason": native_reason or "ROCM_COMPILER_ABSENT_AND_NO_CONTAINER_SPECIFIED",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline GPU-less real-ROCm-compiler 3-arch HSACO verification gate.")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--toolchain", type=str, default="1.100.1")
    ap.add_argument("--rocm-container", type=str, default=os.environ.get("TV_ROCM_OFFLINE_CONTAINER", "").strip() or None)
    ap.add_argument("--rust-gate-bin", type=Path, default=None)
    ap.add_argument("--arches", type=str, default=",".join(DEFAULT_OFFLINE_ARCHES))
    ap.add_argument("--in-container", action="store_true")
    args = ap.parse_args(argv)

    arches = tuple(a.strip() for a in args.arches.split(",") if a.strip())
    if args.in_container:
        if args.rust_gate_bin is None:
            print("ERROR: --rust-gate-bin required with --in-container", file=sys.stderr)
            return 2
        rc, doc = run_in_environment_hsaco_verification(args.repo.resolve(), args.out.resolve(), args.rust_gate_bin.resolve(), arches=arches)
    else:
        rc, doc = run_offline_hsaco_gate(
            args.repo.resolve(), args.out.resolve(), toolchain=args.toolchain,
            rocm_container=args.rocm_container, rust_gate_bin=args.rust_gate_bin, arches=arches,
        )
    print(json.dumps({
        "schema": doc.get("schema", OFFLINE_HSACO_SCHEMA),
        "status": doc.get("status"),
        "provenance": doc.get("provenance"),
        "provenance_label": doc.get("provenance_label", OFFLINE_HSACO_PROVENANCE_LABEL),
        "hardware_executed": doc.get("hardware_executed", False),
        "hip_event_completions": doc.get("hip_event_completions", 0),
        "total_hsaco_objects_verified": doc.get("total_hsaco_objects_verified", 0),
        "total_compiled_kernel_entrypoints_verified": doc.get("total_compiled_kernel_entrypoints_verified", 0),
        "zero_register_spills_across_all_targets": doc.get("zero_register_spills_across_all_targets"),
        "architecture_summary": doc.get("architecture_summary"),
        "blocked_reason": doc.get("blocked_reason"),
        "error": doc.get("error"),
        "audit_sha256": doc.get("audit_sha256"),
    }, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
