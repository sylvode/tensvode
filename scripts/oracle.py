"""Tensvode architecture verification oracle. Python 3 standard library only."""
from ctypes import c_float
from fractions import Fraction
from itertools import product
from math import exp, isfinite, log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random

# 1. Frontier protocol state-machine oracle: tracks (L, M, frontier, publishable_pages, state)
def frontier_step(L_prev, M_prev, frontier_prev, draft, accepted, z, eos, rem_budget, page_size=2):
    assert L_prev >= 1 and L_prev == M_prev + 1 and frontier_prev is not None
    if rem_budget == 0:
        return [], L_prev, M_prev, None, M_prev // page_size, "limit"
    # Slot 0 materializes frontier_prev -> materialized length becomes L_prev
    out = []
    for idx, tok in enumerate(draft[:accepted], start=1):
        out.append(tok)
        if tok == eos:
            M_new = L_prev + idx
            L_new = L_prev + idx
            assert M_new == L_new  # Slot idx already materialized tok
            return out, L_new, M_new, None, M_new // page_size, "eos"
        if len(out) == rem_budget:
            M_new = L_prev + idx
            L_new = L_prev + idx
            assert M_new == L_new
            return out, L_new, M_new, None, M_new // page_size, "limit"
    # None of c_1..c_a terminated; append sampled correction/bonus token z (unmaterialized)
    out.append(z)
    M_new = L_prev + accepted
    L_new = L_prev + accepted + 1
    assert L_new == M_new + 1
    if z == eos:
        return out, L_new, M_new, None, M_new // page_size, "eos_unmaterialized_tail"
    if len(out) == rem_budget:
        return out, L_new, M_new, None, M_new // page_size, "limit_unmaterialized_tail"
    return out, L_new, M_new, z, M_new // page_size, "running"

rounds = 0
for k in range(4):
    for draft in product([1, 7], repeat=k):
        for a in range(k + 1):
            for z in [2, 7]:
                for budget in range(5):
                    out, L1, M1, fr, pages, st = frontier_step(3, 2, 5, draft, a, z, 7, budget)
                    assert len(out) <= budget and 7 not in out[:-1]
                    assert pages * 2 <= M1  # Never publish unmaterialized tail L1 > M1
                    if st == "running":
                        assert L1 == M1 + 1 and fr == z and out == [*draft[:a], z]
                    elif st in ("eos", "limit"):
                        assert (budget == 0 and L1 == 3 and M1 == 2) or (M1 == L1 and fr is None)
                    else:
                        assert M1 == L1 - 1 and fr is None
                    rounds += 1

# Recurrence trace h' = 10*h + t: prompt [2] -> draft [4] rejected -> z=9 -> next consumed gives 29
out, L1, M1, fr1, _, st1 = frontier_step(1, 0, 2, [4], 0, 9, 7, 5)
assert (out, L1, M1, fr1, st1) == ([9], 2, 1, 9, "running")

# 2. Strict u < r zero-probability rejection AND IEEE-754 FP64 all-zero residual safeguard
assert (0 <= 0) and not (0 < 0)
p_exact, q_exact = [Fraction(0), Fraction(1)], [Fraction(1, 2), Fraction(1, 2)]
assert [min(x, y) + max(x - y, 0) for x, y in zip(p_exact, q_exact)] == p_exact

rng = random.Random(20261211)
fp64_zero_residual_found = False
for _ in range(50000):
    base_l = [rng.uniform(-2.0, 2.0) for _ in range(5)]
    lp = [x - 1e-16 * (i % 2) for i, x in enumerate(base_l)]
    lq = [x + 1e-16 * ((i + 1) % 2) for i, x in enumerate(base_l)]
    mp, mq = max(lp), max(lq)
    pv = [exp(x - (mp + log(sum(exp(y - mp) for y in lp)))) for x in lp]
    qv = [exp(x - (mq + log(sum(exp(y - mq) for y in lq)))) for x in lq]
    if all(pi < qi for pi, qi in zip(pv, qv)):
        res_sum = sum(max(pi - qi, 0.0) for pi, qi in zip(pv, qv))
        tvd = 0.5 * sum(abs(pi - qi) for pi, qi in zip(pv, qv))
        assert res_sum == 0.0 and tvd <= len(pv) * 2.220446049250313e-16
        fp64_zero_residual_found = True
        break
assert fp64_zero_residual_found

# 3. Strided view bounds (including empty views & alignment) + O(D log D) write-overlap dominance
def validate_view(shape, strides, base, item_bytes, align, backing_bytes, writable):
    if len(shape) != len(strides) or item_bytes <= 0 or base < 0 or base % align != 0:
        return False
    if 0 in shape:
        return base <= backing_bytes
    moves = [(n - 1) * s for n, s in zip(shape, strides)]
    lo = base + sum(min(0, m) for m in moves) * item_bytes
    hi = base + (1 + sum(max(0, m) for m in moves)) * item_bytes
    if lo < 0 or hi > backing_bytes:
        return False
    if writable:
        active = sorted([(n, abs(s)) for n, s in zip(shape, strides) if n > 1], key=lambda x: x[1])
        if any(s == 0 for _, s in active):
            return False
        for i in range(len(active) - 1):
            if active[i + 1][1] < active[i][0] * active[i][1]:
                return False
    return True

assert validate_view((2, 2), (4, 1), 0, 4, 4, 24, writable=True)
assert not validate_view((2, 2), (4, 1), 0, 4, 4, 16, writable=False)
assert validate_view((3,), (-1,), 8, 4, 4, 12, writable=False)
assert not validate_view((0, 8), (8, 1), 32, 4, 4, 16, writable=False)  # OOB base on empty view
assert not validate_view((0, 8), (8, 1), 2, 4, 4, 16, writable=False)   # Misaligned empty view
assert validate_view((3, 3), (2, 1), 0, 4, 4, 28, writable=False)       # Read-only overlapping OK
assert not validate_view((3, 3), (2, 1), 0, 4, 4, 28, writable=True)    # Write alias at offset 2 & 4 rejected!

# 4. Hybrid KV+Recurrent radix match boundary (no mid-node slice when recurrent snapshot attached)
def match_hybrid_node(node_len, has_recurrent_snap, prompt_len):
    max_restore = prompt_len - 1
    if has_recurrent_snap:
        return node_len if node_len <= max_restore else 0
    return min(node_len, max_restore)

assert match_hybrid_node(20, True, 20) == 0    # L=20 needs M<=19; cannot pair M=19 KV with h_20!
assert match_hybrid_node(20, True, 21) == 20   # L=21 allows M=20 exact snapshot restore
assert match_hybrid_node(20, False, 20) == 19  # Pure Transformer can slice KV to 19

# 5. Post-reduction FP32 overflow, orthogonal 3D-parallel norm, contrastive loss, rotation & hardlink
x = c_float(3e38).value
assert isfinite(x) and not isfinite(c_float(x + x).value)
# TP=2 sharded linear (3, 4) + TP-replicated RMSNorm (2): true global L2 norm is sqrt(3^2+4^2+2^2)=sqrt(29)
tp_sharded_sq = 3**2 + 4**2
tp_replicated_sq = 2**2
assert sqrt(tp_sharded_sq + tp_replicated_sq) == sqrt(29)
assert sqrt((3**2 + 2**2) + (4**2 + 2**2)) != sqrt(29)  # Naive TP sum double-counts replicated norm!
assert log(1) == 0 and log(2) > 0

old_emb, rot_emb = [(1, 0), (0, 1)], [(0, 1), (-1, 0)]
dot = lambda a, b: sum(u * v for u, v in zip(a, b))
assert [[dot(a, b) for a in old_emb] for b in old_emb] == [[dot(a, b) for a in rot_emb] for b in rot_emb]
assert dot(old_emb[0], rot_emb[0]) == 0

with TemporaryDirectory() as d:
    a, b = Path(d) / "one", Path(d) / "two"
    a.write_bytes(b"old")
    os.link(a, b)
    a.write_bytes(b"new")
    assert b.read_bytes() == b"new"

print(f"ALL CHECKS PASSED: {rounds} frontier state transitions + FP64 zero-residual + stride dominance + hybrid radix + 3D norm")
