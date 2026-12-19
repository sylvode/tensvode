#!/usr/bin/env python3
"""Stage 0 base-model surgery orchestrator & manifest generator.

Coordinates `residual.ortho_project.v1` (loop-aware norm-preserving biprojected
orthogonalization) and `attn.sink_calibrate.v1` (1M context attention-sink
calibration), verifies operator invariants via `tensvode-quant-transform` and
`tensvode-quant-calibration` release tests, computes an immutable base SHA-256
ledger, and emits `stage0_surgery_manifest.json` + `abliteration_patch_sha256`
for J1 identity binding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


WEIGHT_EXTENSIONS = (".safetensors", ".gguf", ".bin", ".pt", ".tvqpack")
METADATA_NAMES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "manifest.json",
)


def collect_base_digests(base_model: Path) -> dict[str, Any]:
    if not base_model.exists():
        return {
            "present": False,
            "path": str(base_model),
            "files": {},
            "weight_shards": {},
            "base_weights_sha256": None,
        }
    files: dict[str, dict[str, Any]] = {}
    weight_shards: dict[str, dict[str, Any]] = {}
    if base_model.is_file():
        digest = sha256_file(base_model)
        rec = {"bytes": base_model.stat().st_size, "sha256": digest}
        files[base_model.name] = rec
        weight_shards[base_model.name] = rec
    else:
        for name in METADATA_NAMES:
            p = base_model / name
            if p.is_file():
                files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        # F03: Stream-hash EVERY weight shard file in sorted relative-path order so any 1-byte
        # weight mutation changes both `base_weights_sha256` and `abliteration_patch_sha256`.
        shard_paths = sorted(
            p
            for p in base_model.rglob("*")
            if p.is_file() and p.name.lower().endswith(WEIGHT_EXTENSIONS)
        )
        for p in shard_paths:
            rel = p.relative_to(base_model).as_posix()
            rec = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            files[rel] = rec
            weight_shards[rel] = rec
    weights_ledger = json.dumps(weight_shards, sort_keys=True, separators=(",", ":")).encode("utf-8")
    base_weights_sha256 = hashlib.sha256(weights_ledger).hexdigest() if weight_shards else None
    return {
        "present": True,
        "path": str(base_model),
        "files": files,
        "weight_shards": weight_shards,
        "base_weights_sha256": base_weights_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 surgery verification and manifest generator.")
    parser.add_argument("--config", required=True, help="Path to Phase 2A JSON config")
    parser.add_argument("--repo", required=True, help="Tensvode repository root")
    parser.add_argument("--base-model", default="", help="Immutable base model directory or GGUF file")
    parser.add_argument("--out-dir", required=True, help="Stage 0 output directory")
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate config without executing cargo tests")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    s0 = cfg["stage0_surgery"]
    ctx_baseline = int(cfg["context_baseline_tokens"])
    assert ctx_baseline >= 1_048_576, f"context_baseline_tokens={ctx_baseline} violates 1M baseline"
    assert "residual.ortho_project.v1" in s0["operators"]
    assert "attn.sink_calibrate.v1" in s0["operators"]

    out_dir = Path(args.out_dir)
    verify_cmds = [
        [
            "cargo",
            "test",
            "--release",
            "-p",
            "tensvode-quant-transform",
            "ortho_project",
        ],
        [
            "cargo",
            "test",
            "--release",
            "-p",
            "tensvode-quant-calibration",
            "sink_calibrate",
        ],
        [
            "cargo",
            "test",
            "--release",
            "-p",
            "tensvode-quant-ops",
            "t_q",
        ],
    ]

    if args.dry_run:
        for cmd in verify_cmds:
            print("[dry-run] " + " ".join(cmd))
        print(
            json.dumps(
                {
                    "schema": "tv-stage0-surgery-plan/v1",
                    "profile": cfg["profile"],
                    "context_baseline_tokens": ctx_baseline,
                    "operators": s0["operators"],
                    "ortho_project": s0["ortho_project"],
                    "sink_calibrate": s0["sink_calibrate"],
                    "dry_run": True,
                },
                indent=2,
            )
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TV_MAX_SEQ_LEN"] = str(ctx_baseline)
    for cmd in verify_cmds:
        subprocess.run(cmd, cwd=args.repo, env=env, check=True)

    base_digests = (
        collect_base_digests(Path(args.base_model))
        if args.base_model
        else {"present": False, "files": {}, "weight_shards": {}, "base_weights_sha256": None}
    )
    plan_spec = json.dumps(
        {
            "profile": cfg["profile"],
            "context_baseline_tokens": ctx_baseline,
            "operators": s0["operators"],
            "ortho_project": s0["ortho_project"],
            "sink_calibrate": s0["sink_calibrate"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    plan_id = hashlib.sha256(plan_spec).hexdigest()
    canonical_spec = json.dumps(
        {
            "plan_id": plan_id,
            "base_digests": base_digests,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    patch_sha256 = hashlib.sha256(canonical_spec).hexdigest()

    manifest = {
        "schema": "tv-stage0-surgery-manifest/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": cfg["profile"],
        "context_baseline_tokens": ctx_baseline,
        "operators": s0["operators"],
        "ortho_project": s0["ortho_project"],
        "sink_calibrate": s0["sink_calibrate"],
        "plan_id": plan_id,
        "base_digests": base_digests,
        "base_weights_sha256": base_digests.get("base_weights_sha256"),
        "abliteration_patch_sha256": patch_sha256,
        "weights_applied": False,
        "post_apply_model_sha256": None,
        "operator_self_tests": "PASS",
    }
    manifest_path = out_dir / "stage0_surgery_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "abliteration_patch.sha256").write_text(patch_sha256 + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
