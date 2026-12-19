#!/usr/bin/env python3
"""Independent analytic & IEEE-754 effective-step oracle for D14 (never calls TV kernels)."""
from __future__ import annotations

import json
import math
from pathlib import Path


def eval_case(fn_name: str, x: float, grad: float, h: float, tol: float = 1e-6) -> str:
    if not (math.isfinite(x) and math.isfinite(grad) and math.isfinite(h) and h > 0.0 and tol >= 0.0):
        return "INVALID_INPUT"
    xp = x + h
    xm = x - h
    eff_dx = xp - xm
    if not (math.isfinite(xp) and math.isfinite(xm) and math.isfinite(eff_dx) and eff_dx > 0.0):
        return "STEP_COLLAPSED"
    f = (lambda v: v) if fn_name == "linear_x" else (lambda v: v * v)
    num_g = (f(xp) - f(xm)) / eff_dx
    return "PASS" if abs(grad - num_g) <= tol else "FAIL"


def main() -> int:
    cases = json.loads((Path(__file__).with_name("D14-cases.json")).read_text())["cases"]
    for c in cases:
        g = float("nan") if c["grad"] == "NaN" else float(c["grad"])
        got = eval_case(c["fn"], float(c["x"]), g, float(c["h"]))
        assert got == c["expected"], f"{c['id']}: got {got} != {c['expected']}"
    # Prove old buggy IEEE-754 comparison (NaN > tol == False) would have missed D14-03
    assert not (abs(float("nan") - 1.0) > 1e-6)
    # Prove 2^54 + 1e-6 == 2^54 - 1e-6 in IEEE-754 f64
    x54 = float(1 << 54)
    assert (x54 + 1e-6) - (x54 - 1e-6) == 0.0
    print(json.dumps({"direction": "D14", "status": "PASS", "cases_verified": len(cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
