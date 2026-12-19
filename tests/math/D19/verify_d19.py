#!/usr/bin/env python3
"""Independent oracle and negative controls for D19 (CP row-wise partition & ring causal attn)."""

import json
import math
import pathlib
import sys


def boundary(n, p, r):
    return r * (n // p) + min(r, n % p)


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D19-cases.json").read_text(encoding="utf-8"))
    for c in data["cases"]:
        n, w, p = c["num_rows"], c["row_width"], c["cp_size"]
        counts = []
        covered = []
        for r in range(p):
            s, e = boundary(n, p, r), boundary(n, p, r + 1)
            counts.append((e - s) * w)
            covered.extend(range(s, e))
        assert counts == c["expected_scalar_counts"], f"got {counts}"
        assert covered == list(range(n)), "partition must cover [0..n) without gap or dup"

    # Dense FP64 causal attention oracle on 5x4 with future perturbation invariance
    n, d = 5, 4
    q = [[math.sin((r * d + j) * 0.17) for j in range(d)] for r in range(n)]
    k = [[math.cos((r * d + j) * 0.23) for j in range(d)] for r in range(n)]
    v = [[(r * d + j - 10) * 0.15 for j in range(d)] for r in range(n)]

    def causal_attn(v_rows):
        out = []
        sc = 1.0 / math.sqrt(d)
        for i in range(n):
            scores = [sum(q[i][j] * k[t][j] for j in range(d)) * sc for t in range(i + 1)]
            m = max(scores)
            ws = [math.exp(s - m) for s in scores]
            z = sum(ws)
            out.append([sum(ws[t] * v_rows[t][j] for t in range(i + 1)) / z for j in range(d)])
        return out

    o1 = causal_attn(v)
    v2 = [row[:] for row in v]
    v2[4] = [x + 999.0 for x in v2[4]]
    o2 = causal_attn(v2)
    assert o1[:4] == o2[:4] and o1[4] != o2[4]

    print("D19 PASS: CP row partition 5x4/3 -> [8,8,4], empty ranks, contiguous cover, future-invariant causal attn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
