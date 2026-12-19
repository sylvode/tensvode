#!/usr/bin/env python3
"""Independent oracle & single-mutation verdict verifier for D23 (never calls TV kernels)."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def oracle_verdict(ref: dict, cand: dict, mode: str, budget: dict) -> str:
    for k in ("max_kv_abs_err", "abs_median_floor", "abs_p99_floor", "max_kl_divergence"):
        v = budget[k]
        if not math.isfinite(v) or v < 0.0:
            return "INVALID_REFERENCE"
    if any(not math.isfinite(x) for x in ref["logits"] + ref["new_kv_rows"]):
        return "INVALID_REFERENCE"
    if any(not math.isfinite(w) for _, w in ref["top_k_routes"]) or ref["from_retokenized_text"]:
        return "INVALID_REFERENCE"
    if not ref["scale_digest"] or not cand["scale_digest"] or ref["step_idx"] != cand["step_idx"]:
        return "INCONCLUSIVE"
    if cand["from_retokenized_text"]:
        return "FAIL"
    if any(not math.isfinite(x) for x in cand["logits"] + cand["new_kv_rows"]):
        return "FAIL"
    if any(not math.isfinite(w) for _, w in cand["top_k_routes"]):
        return "FAIL"
    if len({e for e, _ in cand["top_k_routes"]}) != len(cand["top_k_routes"]):
        return "FAIL"
    if mode == "exact":
        if any(f32_bits(a) != f32_bits(b) for a, b in zip(ref["new_kv_rows"], cand["new_kv_rows"])):
            return "FAIL"
    return "PASS"


def main() -> int:
    base = {
        "step_idx": 2,
        "from_retokenized_text": False,
        "logits": [0.1, 0.4, 2.7, -0.5],
        "top_k_routes": [(3, 0.6), (7, 0.4)],
        "scale_digest": "scale_sha_v1",
        "new_kv_rows": [0.0, -0.5, 1.0, 0.75],
    }
    budget = {"max_kv_abs_err": 1e-3, "abs_median_floor": 1e-4, "abs_p99_floor": 1e-3, "max_kl_divergence": 1e-3}
    cases = json.loads((Path(__file__).with_name("D23-cases.json")).read_text())["cases"]
    for c in cases:
        ref = json.loads(json.dumps(base))
        cand = json.loads(json.dumps(base))
        b = dict(budget)
        m = c["mutation"]
        if m == "reference_kv_nan":
            ref["new_kv_rows"][0] = float("nan")
        elif m == "candidate_kv_nan":
            cand["new_kv_rows"][0] = float("nan")
        elif m == "candidate_route_nan":
            cand["top_k_routes"][1] = (7, float("nan"))
        elif m == "duplicate_expert_id":
            cand["top_k_routes"] = [(3, 0.5), (3, 0.5)]
        elif m == "step_2_vs_9":
            cand["step_idx"] = 9
        elif m == "kv_pos_vs_neg_zero":
            cand["new_kv_rows"][0] = -0.0
        elif m == "negative_budget":
            b["max_kv_abs_err"] = -1e-4
        elif m == "missing_scale_digest":
            cand["scale_digest"] = ""
        elif m == "retokenized_token":
            cand["from_retokenized_text"] = True
        elif m == "quality_tradeoff_ref_kv_nan":
            ref["new_kv_rows"][1] = float("nan")
        elif m == "quality_tradeoff_step_2_vs_9":
            cand["step_idx"] = 9
        got = oracle_verdict(ref, cand, c["mode"], b)
        assert got == c["expected_verdict"], f"{c['id']}: got {got} != {c['expected_verdict']}"
    print(json.dumps({"direction": "D23", "status": "PASS", "cases_verified": len(cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
