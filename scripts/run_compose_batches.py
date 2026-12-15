#!/usr/bin/env python3
"""Tensvode v0.3 (`tv-compose/v1`) Gate S0 & Phase B (B1-B6) staged batch orchestrator."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def gate_s0_check(repo: Path) -> dict:
    py = sys.executable
    checks = []

    rc, out, err, dt = run_cmd([py, "scripts/check_dep_dag.py", "--self-test"], repo)
    checks.append({"name": "dep_dag_216", "status": "PASS" if rc == 0 else "FAIL", "sec": round(dt, 2), "detail": (out or err).strip()[-300:]})

    rc, out, err, dt = run_cmd([py, "scripts/check_source_limits.py"], repo)
    checks.append({"name": "source_limits", "status": "PASS" if rc == 0 else "FAIL", "sec": round(dt, 2), "detail": (out or err).strip()[-300:]})

    # Verify all 26 C00..C25 manifest records exist
    manifest_dir = repo / "artifacts" / "compose_manifest"
    missing = [f"C{i:02d}.json" for i in range(26) if not (manifest_dir / f"C{i:02d}.json").is_file()]
    checks.append({
        "name": "compose_manifest_26",
        "status": "PASS" if not missing else "FAIL",
        "sec": 0.0,
        "detail": "all 26 records present" if not missing else f"missing: {missing}",
    })

    # Zero CJK / zero /Users/ / zero todo!() across tracked .rs files
    rs_files = subprocess.run(["git", "ls-files", "*.rs"], cwd=repo, capture_output=True, text=True, check=True).stdout.splitlines()
    hygiene_issues = []
    for rel in rs_files:
        p = repo / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "/Users/" in txt:
            hygiene_issues.append(f"{rel}: contains /Users/")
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


def run_batch(repo: Path, batch: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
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
        res = {
            "batch": "B1",
            "nodes": ["V01", "V02"],
            "status": "PASS" if rc == 0 else "FAIL",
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
            res = {"batch": "B2", "nodes": ["V03"], "status": "PASS" if rc == 0 else "FAIL", "elapsed_sec": round(dt, 2), "tail": (out + "\n" + err).strip()[-600:]}
    elif batch == "B3":
        if not os.environ.get("TV_CUDA_HOST_READY"):
            res = {"batch": "B3", "nodes": ["V04", "V05"], "status": "BLOCKED", "reason": "requires Linux NVIDIA GPU / Vast.ai host (set TV_CUDA_HOST_READY=1 on GPU host)"}
        else:
            rc, out, err, dt = run_cmd(["cargo", "test", "-p", "tensvode-cuda-kernels", "cuda_inkling2_tap"], repo)
            res = {"batch": "B3", "nodes": ["V04", "V05"], "status": "PASS" if rc == 0 else "FAIL", "elapsed_sec": round(dt, 2), "tail": (out + "\n" + err).strip()[-600:]}
    elif batch in ("B4", "B5", "B6"):
        rc, out, err, dt = run_cmd(
            ["cargo", "test", "-p", "tensvode-engine-plan", "--test", "compose_matrix_integration", "--no-default-features"],
            repo,
        )
        res = {
            "batch": batch,
            "nodes": {"B4": ["V06"], "B5": ["V07"], "B6": ["V08"]}[batch],
            "status": "PASS" if rc == 0 else "FAIL",
            "elapsed_sec": round(dt, 2),
            "real_external_weight_status": "BLOCKED_UNTIL_REAL_VARLOOP_OR_PROD_PRX_PROVIDED" if batch in ("B4", "B5") else "READY_LOCAL_MODELS",
            "tail": (out + "\n" + err).strip()[-600:],
        }
    else:
        raise ValueError(f"unknown batch {batch}")

    (out_dir / f"{batch}_receipt.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Tensvode v0.3 Gate S0 & B1-B6 runner")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--gate-s0", action="store_true")
    ap.add_argument("--batch", choices=["B1", "B2", "B3", "B4", "B5", "B6", "ALL"])
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/compose_receipts"))
    args = ap.parse_args()

    repo = args.repo.resolve()
    if args.gate_s0:
        rep = gate_s0_check(repo)
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["status"] == "PASS" else 1
    if args.batch:
        batches = ["B1", "B2", "B3", "B4", "B5", "B6"] if args.batch == "ALL" else [args.batch]
        results = [run_batch(repo, b, repo / args.out_dir) for b in batches]
        print(json.dumps({"batches": results}, indent=2, sort_keys=True))
        return 0 if all(r["status"] in ("PASS", "BLOCKED", "SKIPPED") for r in results) else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
