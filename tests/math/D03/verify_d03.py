#!/usr/bin/env python3
"""Independent D03 oracle: exact binary-rational dot products and Higham error bounds."""
from __future__ import annotations

import json
import math
import struct
from fractions import Fraction
from pathlib import Path


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def exact_rational_dot(a: list[float], b: list[float]) -> tuple[Fraction, Fraction]:
    assert len(a) == len(b)
    exact_sum = Fraction(0)
    abs_prod_sum = Fraction(0)
    for x, y in zip(a, b):
        fx = Fraction.from_float(f32(x))
        fy = Fraction.from_float(f32(y))
        exact_sum += fx * fy
        abs_prod_sum += abs(fx) * abs(fy)
    return exact_sum, abs_prod_sum


def scalar_fp64_accum_f32(a: list[float], b: list[float]) -> float:
    acc = 0.0
    for x, y in zip(a, b):
        acc += float(f32(x)) * float(f32(y))
    return f32(acc)


def main() -> int:
    cases = json.loads((Path(__file__).parent / "D03-cases.json").read_text(encoding="utf-8"))["cases"]
    u64 = 2.0 ** -53
    u32 = 2.0 ** -24
    checked = 0

    for c in cases:
        if "a" in c:
            a = [f32(v) for v in c["a"]]
            b = [f32(v) for v in c["b"]]
        else:
            n = int(c["len"])
            a = [f32(math.sin(i * 0.13 + 0.1)) for i in range(n)]
            b = [f32(math.cos(i * 0.29 - 0.2)) for i in range(n)]

        exact, abs_sum = exact_rational_dot(a, b)
        got = scalar_fp64_accum_f32(a, b)
        err = abs(Fraction.from_float(got) - exact)
        n = len(a)
        # FP64 accumulation bound + FP32 writeback rounding bound:
        bound = float(abs_sum) * (n * u64 / (1.0 - n * u64)) + u32 * abs(float(exact)) + 1e-38
        assert float(err) <= bound, f"D03 case {c['id']} exceeded bound: err={float(err)} bound={bound}"

        # Permutation invariance check against exact rational dot:
        rev_got = scalar_fp64_accum_f32(list(reversed(a)), list(reversed(b)))
        rev_err = abs(Fraction.from_float(rev_got) - exact)
        assert float(rev_err) <= bound
        checked += 1

    print(json.dumps({"direction": "D03", "status": "PASS", "cases_verified": checked}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
