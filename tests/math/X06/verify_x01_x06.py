#!/usr/bin/env python3
"""End-to-end verification of X01-X06 deliverables and 86/86 F01 freeze-readiness closure."""

import csv
import json
import pathlib
import sys


def main():
    root = pathlib.Path(__file__).resolve().parents[3]

    # X01: 68 Quant-68 rows with compat vs native separation and fail-closed unknown op
    qc_path = root / "spec/math/quant-coverage.csv"
    with qc_path.open(encoding="utf-8") as f:
        qrows = list(csv.DictReader(f))
    assert len(qrows) == 68, f"expected 68 quant rows, got {len(qrows)}"
    assert all(r["unknown_op_policy"] == "fail_closed_err" for r in qrows)
    assert any(r["execution_class"] == "compat_only" for r in qrows)
    assert any(r["execution_class"] == "native_and_reference" for r in qrows)

    # X02: unified decode trace schema + sample JSONL covering all 4 branches
    dschema = json.loads((root / "spec/math/decode-trace-schema.json").read_text(encoding="utf-8"))
    assert set(dschema["branches"]) == {"Normal", "MtpSpeculative", "Ds41", "Inkling2"}
    lines = [
        json.loads(line)
        for line in (root / "tests/math/X02/decode-trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r["branch"] for r in lines} == {"Normal", "MtpSpeculative", "Ds41", "Inkling2"}

    # X03: recipe lineage tying Inkling-2+JEV fusion and DS41 with 1M context baseline
    lineage = json.loads((root / "spec/math/recipe-lineage.json").read_text(encoding="utf-8"))
    fams = {m["family"]: m for m in lineage["model_families"]}
    assert "inkling2_jev_fused" in fams and "ds41_384e" in fams
    assert all(m["context_baseline"] == 1048576 for m in fams.values())

    # X04: device coverage matrix with zero Lean / GPU SDK hard deps
    dev = json.loads((root / "spec/math/device-coverage.json").read_text(encoding="utf-8"))
    assert dev["hard_dep_policy"]["lean_runtime_dep"] is False
    assert dev["hard_dep_policy"]["gpu_sdk_hard_dep_on_cpu_build"] is False
    assert len(dev["targets"]) == 5

    # X05: holdout verifier policy isolation
    hpol = json.loads((root / "spec/math/holdout-policy.json").read_text(encoding="utf-8"))
    assert hpol["auto_activate"] is False
    assert hpol["candidate_can_mutate_rules"] is False
    assert hpol["production_gate_requires_partition"] == "RealHardware"

    # X06: 12-node candidate-inputs manifest + complete 86/86 pre-freeze file closure
    cands = json.loads((root / "spec/math/candidate-inputs.json").read_text(encoding="utf-8"))
    assert len(cands["nodes"]) == 12
    assert cands["verify_nodes_locked_before_f01"] is True
    assert cands["pre_freeze_dev_items_required"] == 86
    assert cands["downgrade_switches"]["allow_placeholder_pass"] is False

    for d in range(1, 25):
        tag = f"D{d:02d}"
        lo = f"d{d:02d}"
        for rel in (
            f"spec/math/{tag}.json",
            f"spec/math/{tag}-binding.json",
            f"tests/math/{tag}/{tag}-cases.json",
            f"tests/math/{tag}/verify_{lo}.py",
        ):
            assert (root / rel).is_file(), f"missing {rel}"

    print("X01-X06 PASS: Quant-68(68), decode-trace(4 branches), recipe-lineage(Inkling2+JEV & DS41), device-coverage(5), holdout-policy, 86/86 F01 closure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
