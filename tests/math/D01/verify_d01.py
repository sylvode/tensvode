#!/usr/bin/env python3
"""Independent D01 oracle: exhaustive 85,184 3D stride layouts + edge cases."""
from __future__ import annotations

import itertools
import json
from pathlib import Path


def ground_truth_has_overlap(dims: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    if any(d == 0 for d in dims):
        return False
    seen: set[int] = set()
    for coord in itertools.product(*(range(d) for d in dims)):
        off = sum(c * s for c, s in zip(coord, strides))
        if off in seen:
            return True
        seen.add(off)
    return False


def fast_stride_dominance(dims: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    if len(dims) != len(strides) or len(dims) > 6:
        raise ValueError("rank mismatch or exceeds MAX_TENSOR_RANK")
    if any(d == 0 for d in dims):
        return True
    active = []
    for n, s in zip(dims, strides):
        if n > 1:
            abs_s = abs(s)
            if abs_s == 0:
                return False
            active.append((n, abs_s))
    active.sort(key=lambda pair: pair[1])
    for i in range(len(active) - 1):
        n_cur, s_cur = active[i]
        _, s_next = active[i + 1]
        if s_next < n_cur * s_cur:
            return False
    return True


def main() -> int:
    cases = json.loads((Path(__file__).parent / "D01-cases.json").read_text(encoding="utf-8"))
    grid = cases["exhaustive_3d_grid"]
    d_lo, d_hi = grid["dims_range"]
    s_lo, s_hi = grid["strides_range"]

    total = 0
    proven_disjoint = 0
    confirmed_overlap = 0
    conservative_reject = 0
    false_accepts = 0

    dim_triples = list(itertools.product(range(d_lo, d_hi + 1), repeat=3))
    stride_triples = list(itertools.product(range(s_lo, s_hi + 1), repeat=3))
    for dims in dim_triples:
        for strides in stride_triples:
            total += 1
            dom_ok = fast_stride_dominance(dims, strides)
            gt_overlap = ground_truth_has_overlap(dims, strides)
            if dom_ok:
                proven_disjoint += 1
                if gt_overlap:
                    false_accepts += 1
            else:
                if gt_overlap:
                    confirmed_overlap += 1
                else:
                    conservative_reject += 1

    assert total == grid["expected_total_samples"], f"expected 85184, got {total}"
    assert false_accepts == 0, f"D01 soundness violation: {false_accepts} false accepts!"

    for ec in cases["edge_cases"]:
        dims = tuple(ec["dims"])
        strides = tuple(ec["strides"])
        if ec.get("expect_error"):
            try:
                fast_stride_dominance(dims, strides)
            except ValueError:
                continue
            raise AssertionError(f"expected error for {ec['id']}")
        got = fast_stride_dominance(dims, strides)
        assert got == ec["expect_disjoint"], f"mismatch on {ec['id']}: {got}"

    print(
        json.dumps(
            {
                "direction": "D01",
                "status": "PASS",
                "total_3d_layouts": total,
                "proven_disjoint": proven_disjoint,
                "confirmed_overlap": confirmed_overlap,
                "conservative_reject": conservative_reject,
                "false_accepts": false_accepts,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
