#!/usr/bin/env python3
"""Independent oracle and negative controls for D11 (Recurrent dynamics & transient gain)."""

import json
import math
import pathlib
import sys


def matmul_2x2(a, b):
    return [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]


def matpow_2x2(a, k):
    res = [[1.0, 0.0], [0.0, 1.0]]
    base = [row[:] for row in a]
    while k > 0:
        if k & 1:
            res = matmul_2x2(res, base)
        k >>= 1
        if k > 0:
            base = matmul_2x2(base, base)
    return res


def sigma_max_2x2(m):
    # Closed-form top singular value of a 2x2 real matrix via eigenvalues of M^T M
    a = m[0][0] * m[0][0] + m[1][0] * m[1][0]
    b = m[0][0] * m[0][1] + m[1][0] * m[1][1]
    d = m[0][1] * m[0][1] + m[1][1] * m[1][1]
    tr = a + d
    disc = math.sqrt(max(0.0, (a - d) ** 2 + 4.0 * b * b))
    lam_max = 0.5 * (tr + disc)
    return math.sqrt(max(0.0, lam_max))


def main():
    cases_path = pathlib.Path(__file__).with_name("D11-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))

    # Case 1: Jordan-like non-normal matrix [[0.9, 5.0], [0.0, 0.9]] (spectral radius 0.9 < 1)
    c1 = data["cases"][0]
    m1 = c1["matrix"]
    gains1 = {h: sigma_max_2x2(matpow_2x2(m1, h)) for h in c1["horizons"]}
    # Peak occurs around k ~ 10 (k * 0.9^(k-1) * 5.0 ~ 19.4)
    assert max(gains1.values()) > 15.0, f"expected large transient amplification, got {gains1}"
    assert gains1[8] > gains1[1], "transient gain must rise between k=1 and k=8"
    unverified = [h for h in c1["horizons"] if h > c1["calibrated_max_steps"]]
    assert unverified == [16]

    # Case 2: Row L2 norms <= 1.0 (row 0 = sqrt(0.8^2 + 0.6^2) = 1.0, row 1 = 0.8),
    # yet ||A^k||_2 transiently exceeds 1.0!
    c2 = data["cases"][1]
    m2 = c2["matrix"]
    row_norms = [math.sqrt(r[0] ** 2 + r[1] ** 2) for r in m2]
    assert max(row_norms) <= 1.0 + 1e-12
    gains2 = {h: sigma_max_2x2(matpow_2x2(m2, h)) for h in c2["horizons"]}
    assert gains2[1] > 1.1 and gains2[2] > 1.0, f"expected transient gain > 1 despite row norms <= 1: {gains2}"

    # Case 3: Causal conv ring wraparound + rollback exact pointer invariance
    c3 = data["cases"][2]
    k_dim = c3["conv_kernel_dim"]
    ring = [0.0] * k_dim
    pos = 0
    history = []
    inputs = [1.0, 2.0, 3.0, 4.0, 5.0]
    for x in inputs:
        ring[pos] = x
        pos = (pos + 1) % k_dim
        ordered = [ring[(pos + j) % k_dim] for j in range(k_dim)]
        history.append((pos, list(ring), ordered))

    # Rollback to accept_slot=2 and continue with [9.0, 10.0]
    rb_pos, rb_ring, _ = history[c3["accept_slot"]]
    rb_ring = list(rb_ring)
    rb_outs = []
    for x in [9.0, 10.0]:
        rb_ring[rb_pos] = x
        rb_pos = (rb_pos + 1) % k_dim
        rb_outs.append([rb_ring[(rb_pos + j) % k_dim] for j in range(k_dim)])

    # Direct reference from scratch on [1.0, 2.0, 3.0, 9.0, 10.0]
    ref_ring = [0.0] * k_dim
    ref_pos = 0
    ref_outs = []
    for idx, x in enumerate([1.0, 2.0, 3.0, 9.0, 10.0]):
        ref_ring[ref_pos] = x
        ref_pos = (ref_pos + 1) % k_dim
        if idx >= 3:
            ref_outs.append([ref_ring[(ref_pos + j) % k_dim] for j in range(k_dim)])

    assert rb_pos == ref_pos and rb_ring == ref_ring and rb_outs == ref_outs

    print("D11 PASS: non-normal transient gain (incl. row-norm<=1 trap), unverified horizon, conv-ring rollback")
    return 0


if __name__ == "__main__":
    sys.exit(main())
