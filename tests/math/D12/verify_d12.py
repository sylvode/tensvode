#!/usr/bin/env python3
"""Independent oracle and negative controls for D12 (Sparse MoE routing & availability policy)."""

import json
import math
import pathlib
import sys


def route(raw_logits, bias, statuses, configured_top_k, policy, scoring="sigmoid", norm_topk=True, scale=1.0):
    if configured_top_k <= 0:
        raise ValueError("configured_top_k must be > 0")
    if "unexpected_missing" in statuses:
        raise ValueError("unexpected missing tensor must fail closed")
    scores = []
    for r in raw_logits:
        if scoring == "sigmoid":
            scores.append(1.0 / (1.0 + math.exp(-r)))
        else:
            sp = r if r > 20.0 else (math.exp(r) if r < -20.0 else math.log1p(math.exp(r)))
            scores.append(math.sqrt(sp))
    avail = [(i, scores[i] + (bias[i] if i < len(bias) else 0.0)) for i, st in enumerate(statuses) if st == "available"]
    if not avail:
        raise ValueError("zero available experts")
    if policy == "strict" and len(avail) < configured_top_k:
        raise ValueError("strict policy violated")
    avail.sort(key=lambda pair: (-pair[1], pair[0]))
    k = min(configured_top_k, len(avail))
    chosen = [eid for eid, _ in avail[:k]]
    raw_w = [scores[eid] for eid in chosen]
    denom = (sum(raw_w) + 1e-20) if (norm_topk and k > 1) else 1.0
    weights = [(w / denom) * scale for w in raw_w]
    return chosen, weights


def main():
    cases_path = pathlib.Path(__file__).with_name("D12-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))

    # Case 1: configured 3, available 2 -> strict rejects, shrink returns [0, 2]
    c1 = data["cases"][0]
    try:
        route(c1["raw_logits"], [0.0] * 3, c1["statuses"], c1["configured_top_k"], "strict")
    except ValueError:
        pass
    else:
        raise AssertionError("strict policy must reject 2 available < 3 configured")
    ids, ws = route(c1["raw_logits"], [0.0] * 3, c1["statuses"], c1["configured_top_k"], "shrink", scale=2.5)
    assert ids == c1["expect_shrink_ids"] == [0, 2]
    assert abs(sum(ws) - 2.5) < 1e-12

    # Case 2: 1 available -> k=1 does not normalize by w_sum
    c2 = data["cases"][1]
    ids2, ws2 = route(c2["raw_logits"], [0.0] * 3, c2["statuses"], c2["configured_top_k"], "shrink", scale=c2["routed_scaling_factor"])
    assert ids2 == [1] and abs(ws2[0] - c2["expected_weight"]) < 1e-12

    # Case 3: unexpected missing tensor rejected even under shrink policy
    c3 = data["cases"][2]
    try:
        route([1.0, 2.0, 3.0], [0.0] * 3, c3["statuses"], 2, "shrink")
    except ValueError:
        pass
    else:
        raise AssertionError("unexpected missing tensor must be rejected")

    # Case 4: empty available set rejected
    try:
        route([1.0, 2.0], [0.0, 0.0], ["planned_pruned", "planned_pruned"], 1, "shrink")
    except ValueError:
        pass
    else:
        raise AssertionError("empty available set must be rejected")

    # Case 5: last-slot tie break by lowest expert ID + bias only affects rank
    c4 = data["cases"][3]
    ids4, ws4 = route(c4["raw_logits"], c4["bias"], ["available"] * 4, c4["configured_top_k"], "strict")
    assert ids4 == c4["expected_ids"] == [1, 2]
    assert abs(ws4[0] - 0.5) < 1e-12 and abs(ws4[1] - 0.5) < 1e-12

    print("D12 PASS: strict vs shrink, 1-avail unnormalized, unexpected-missing reject, empty reject, ID tie-break")
    return 0


if __name__ == "__main__":
    sys.exit(main())
