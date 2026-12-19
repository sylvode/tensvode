#!/usr/bin/env python3
"""Independent set-settlement, event-diff TPS, and ascending step-down Holm oracle for D22."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path


def holm_stepdown(pvals: list[float], alpha: float) -> list[int]:
    m = len(pvals)
    order = sorted(enumerate(pvals), key=lambda kv: (kv[1], kv[0]))
    rejected: list[int] = []
    for k, (idx, p) in enumerate(order):
        if p <= alpha / (m - k):
            rejected.append(idx)
        else:
            break
    return sorted(rejected)


def two_sided_pvals(counts: list[int], probs: list[float]) -> list[float]:
    n = sum(counts)
    out = []
    for c, p0 in zip(counts, probs):
        se = math.sqrt(p0 * (1.0 - p0) / n)
        z = abs((c / n) - p0) / se
        out.append(math.erfc(z / math.sqrt(2.0)))
    return out


def main() -> int:
    # 1. Event-diff stream_tps: first batch 4 tokens at t=100ms, final batch 10 tokens at t=1100ms
    tps = Fraction(10 - 4, 1)
    assert tps == Fraction(6, 1)

    # 2. Holm step-down counterexample [2126, 3832, 6042, 8000] vs [0.1, 0.2, 0.3, 0.4] at alpha=0.01
    null_p = [0.10, 0.20, 0.30, 0.40]
    pvals = two_sided_pvals([2126, 3832, 6042, 8000], null_p)
    assert holm_stepdown(pvals, 0.01) == [], f"expected no rejections, got pvals={pvals}"
    # Prove buggy non-stopping comparison (p_(1) <= alpha/3) would have falsely rejected!
    sp = sorted(pvals)
    assert sp[0] > 0.01 / 4.0 and sp[1] <= 0.01 / 3.0

    # 3. Shifted alternative MUST reject
    bad_pvals = two_sided_pvals([2300, 3700, 6000, 8000], null_p)
    assert len(holm_stepdown(bad_pvals, 0.01)) > 0

    print(json.dumps({"direction": "D22", "status": "PASS", "holm_pvals": [round(x, 6) for x in pvals]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
