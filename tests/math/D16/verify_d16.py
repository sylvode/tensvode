#!/usr/bin/env python3
"""Independent oracle and negative controls for D16 (Centered covariance rank & JEPA controls)."""

import json
import math
import pathlib
import sys


def centered_eff_rank(rows):
    n = len(rows)
    d = len(rows[0])
    if n < 2:
        return None, 0.0
    mean = [sum(r[c] for r in rows) / n for c in range(d)]
    centered = [[r[c] - mean[c] for c in range(d)] for r in rows]
    # Compute Gram matrix on min(n, d) side (here d <= 4 so d x d covariance)
    cov = [[sum(centered[i][a] * centered[i][b] for i in range(n)) / (n - 1) for b in range(d)] for a in range(d)]
    tr = sum(cov[i][i] for i in range(d))
    if tr <= 0.0:
        return 0.0, 0.0
    # Jacobi eigenvalues on normalized d x d symmetric matrix
    m = [[cov[a][b] / tr for b in range(d)] for a in range(d)]
    for _ in range(64):
        changed = False
        for p in range(d):
            for q in range(p + 1, d):
                a = m[p][q]
                if abs(a) <= 1e-14:
                    continue
                changed = True
                t0 = (m[q][q] - m[p][p]) / (2.0 * a)
                t = (1.0 if t0 >= 0 else -1.0) / (abs(t0) + math.hypot(t0, 1.0))
                c = 1.0 / math.hypot(t, 1.0)
                s = c * t
                m[p][p] -= t * a
                m[q][q] += t * a
                m[p][q] = m[q][p] = 0.0
                for r in range(d):
                    if r == p or r == q:
                        continue
                    u, v = m[r][p], m[r][q]
                    m[r][p] = m[p][r] = c * u - s * v
                    m[r][q] = m[q][r] = s * u + c * v
        if not changed:
            break
    eigs = [max(0.0, m[i][i]) for i in range(d)]
    pos = [e for e in eigs if e > 1e-14]
    z = sum(pos)
    ent = -sum((e / z) * math.log(e / z) for e in pos)
    return math.exp(ent), tr


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D16-cases.json").read_text(encoding="utf-8"))
    c1 = data["cases"][0]
    rank, _ = centered_eff_rank(c1["rows"])
    cap = min(len(c1["rows"]) - 1, len(c1["rows"][0]))
    assert cap == c1["expected_rank_cap"] == 1
    assert abs(rank - c1["expected_rank"]) < 1e-9
    assert cap < 1.5, "N=2 cap=1 < 1.5 must classify as InsufficientSamples"

    # Constant vectors -> rank 0, trace 0
    r_const, tr_const = centered_eff_rank([[2.5, -1.0]] * 5)
    assert r_const == 0.0 and tr_const == 0.0

    # 8 trajectories, 4 orthogonal features -> H rank == 4.0; projection keeping dim 0 -> Z rank == 1.0
    h_rows, z_rows = [], []
    for idx in range(8):
        b0 = 1.0 if (idx & 1) else -1.0
        b1 = 1.0 if (idx & 2) else -1.0
        b2 = 1.0 if (idx & 4) else -1.0
        b3 = 1.0 if ((idx & 1) ^ ((idx >> 1) & 1) ^ ((idx >> 2) & 1)) else -1.0
        h_rows.append([b0, b1, b2, b3])
        z_rows.append([b0, 0.0, 0.0, 0.0])
    r_h, _ = centered_eff_rank(h_rows)
    r_z, _ = centered_eff_rank(z_rows)
    assert abs(r_h - 4.0) < 1e-9 and abs(r_z - 1.0) < 1e-9

    print("D16 PASS: centered rank cap min(N-1,D), N=2 insufficient, constant 0, 4->1 JEPA rank drop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
