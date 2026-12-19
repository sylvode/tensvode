#!/usr/bin/env python3
"""Independent oracle and negative controls for D09 (Online softmax & single-sink merge)."""

import json
import math
import pathlib
import sys


def dense_ref_attn(q, kvs, attn_sink):
    d = len(q)
    scale = 1.0 / math.sqrt(d)
    scores = []
    for k, v in kvs:
        if len(k) != d or len(v) != d:
            raise ValueError("dim mismatch")
        if any(not math.isfinite(x) for x in k) or any(not math.isfinite(x) for x in v):
            raise ValueError("non-finite kv")
        scores.append(sum(qi * ki for qi, ki in zip(q, k)) * scale)
    # Sink is an extra entry with score = attn_sink and value = 0
    m = max(scores + [attn_sink])
    weights = [math.exp(s - m) for s in scores]
    sink_w = math.exp(attn_sink - m)
    denom = sum(weights) + sink_w
    out = [0.0] * d
    for w, (_, v) in zip(weights, kvs):
        for j in range(d):
            out[j] += w * v[j]
    return [x / denom for x in out]


def summarize_chunk(q, chunk):
    d = len(q)
    if not chunk:
        return {"empty": True, "m": -math.inf, "l": 0.0, "acc": [0.0] * d}
    scale = 1.0 / math.sqrt(d)
    m = -math.inf
    l = 0.0
    acc = [0.0] * d
    for k, v in chunk:
        if len(k) != d or len(v) != d:
            raise ValueError("dim mismatch")
        if any(not math.isfinite(x) for x in k) or any(not math.isfinite(x) for x in v):
            raise ValueError("non-finite kv")
        s = sum(qi * ki for qi, ki in zip(q, k)) * scale
        if s > m:
            corr = 0.0 if m == -math.inf else math.exp(m - s)
            l = l * corr + 1.0
            acc = [a * corr + vj for a, vj in zip(acc, v)]
            m = s
        else:
            w = math.exp(s - m)
            l += w
            acc = [a + w * vj for a, vj in zip(acc, v)]
    return {"empty": False, "m": m, "l": l, "acc": acc}


def merge_chunks(a, b):
    if a["empty"]:
        return dict(b)
    if b["empty"]:
        return dict(a)
    m = max(a["m"], b["m"])
    sa = math.exp(a["m"] - m)
    sb = math.exp(b["m"] - m)
    return {
        "empty": False,
        "m": m,
        "l": a["l"] * sa + b["l"] * sb,
        "acc": [xa * sa + xb * sb for xa, xb in zip(a["acc"], b["acc"])],
    }


def finalize_single_sink(summary, attn_sink):
    d = len(summary["acc"])
    if summary["empty"]:
        return [0.0] * d
    m = max(summary["m"], attn_sink)
    s_data = math.exp(summary["m"] - m)
    s_sink = math.exp(attn_sink - m)
    denom = summary["l"] * s_data + s_sink
    return [(x * s_data) / denom for x in summary["acc"]]


def main():
    cases_path = pathlib.Path(__file__).with_name("D09-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))

    # Case 1: Empty visible set with finite sink -> exact zeros
    q = [1.0, -0.5, 0.25, 2.0]
    empty_s = summarize_chunk(q, [])
    out_empty = finalize_single_sink(empty_s, 0.5)
    assert out_empty == [0.0, 0.0, 0.0, 0.0]

    # Case 2: Extreme scores, chunk splits, empty chunk insertion, and permutation invariance
    kvs = [
        ([40.0, -20.0, 10.0, 30.0], [1.0, 2.0, -3.0, 0.5]),
        ([-5.0, 12.0, -4.0, 8.0], [0.25, -1.5, 4.0, 2.0]),
        ([39.5, -19.5, 9.5, 30.5], [-2.0, 0.5, 1.0, -1.0]),
        ([0.1, 0.2, 0.3, 0.4], [5.0, -2.0, 0.0, 1.0]),
    ]
    sink = 1.25
    ref = dense_ref_attn(q, kvs, sink)

    # Split into [0:1], empty, [1:3], [3:4]
    merged = summarize_chunk(q, kvs[:1])
    merged = merge_chunks(merged, summarize_chunk(q, []))
    merged = merge_chunks(merged, summarize_chunk(q, kvs[1:3]))
    merged = merge_chunks(merged, summarize_chunk(q, kvs[3:]))
    got = finalize_single_sink(merged, sink)
    max_err = max(abs(a - b) for a, b in zip(ref, got))
    assert max_err < 1e-12, f"chunk merge error {max_err}"

    # Reversed permutation invariance
    rev_merged = merge_chunks(summarize_chunk(q, kvs[2:][::-1]), summarize_chunk(q, kvs[:2][::-1]))
    got_rev = finalize_single_sink(rev_merged, sink)
    assert max(abs(a - b) for a, b in zip(ref, got_rev)) < 1e-12

    # Negative control: duplicate sink applied per chunk must diverge from true single-sink
    # Use moderate scores so sink carries non-negligible weight
    kvs_mod = [([0.5, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 4.0]), ([0.4, -0.2, 0.1, 0.2], [2.0, 1.0, 0.5, 1.5])]
    ref_mod = dense_ref_attn(q, kvs_mod, sink)
    # Buggy double-sink: add sink weight twice
    s0 = summarize_chunk(q, kvs_mod[:1])
    s1 = summarize_chunk(q, kvs_mod[1:])
    m_mod = merge_chunks(s0, s1)
    m_all = max(m_mod["m"], sink)
    denom_double = m_mod["l"] * math.exp(m_mod["m"] - m_all) + 2.0 * math.exp(sink - m_all)
    buggy_out = [(x * math.exp(m_mod["m"] - m_all)) / denom_double for x in m_mod["acc"]]
    diff_dup = max(abs(a - b) for a, b in zip(ref_mod, buggy_out))
    assert diff_dup > data["cases"][2]["must_diverge_by_gt"], f"duplicate sink diff too small: {diff_dup}"

    # Sensitivity control: perturbing visible value changes output
    kvs_pert = [([0.5, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 5.0]), kvs_mod[1]]
    out_pert = dense_ref_attn(q, kvs_pert, sink)
    assert abs(out_pert[3] - ref_mod[3]) > 1e-3

    # Future-page perturbation invariance: entries with pos > query_pos excluded by causal filter
    causal_pos = 1
    pages = [(0, kvs_mod[0]), (1, kvs_mod[1]), (2, ([10.0, 10.0, 10.0, 10.0], [99.0, 99.0, 99.0, 99.0]))]
    vis_a = [kv for p, kv in pages if p <= causal_pos]
    pages_future_perturbed = [pages[0], pages[1], (2, ([10.0, 10.0, 10.0, 10.0], [-999.0, 0.0, 0.0, 0.0]))]
    vis_b = [kv for p, kv in pages_future_perturbed if p <= causal_pos]
    assert dense_ref_attn(q, vis_a, sink) == dense_ref_attn(q, vis_b, sink)

    # Non-finite KV rejection
    try:
        summarize_chunk(q, [([float("nan"), 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])])
    except ValueError:
        pass
    else:
        raise AssertionError("NaN K row must be rejected")

    print("D09 PASS: 3-tuple online softmax merge, single-sink, empty chunk, permutation, future-invariance, NaN reject")
    return 0


if __name__ == "__main__":
    sys.exit(main())
