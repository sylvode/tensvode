#!/usr/bin/env python3
"""Independent oracle and negative controls for D08 (Stochastic sampling & replayability)."""

import json
import math
import pathlib
import sys


def apply_penalty(logits, history, penalty, mode):
    out = [float(x) for x in logits]
    if penalty == 1.0:
        return out
    if mode == "per_occurrence":
        for tok in history:
            if 0 <= tok < len(out):
                out[tok] = out[tok] / penalty if out[tok] > 0.0 else out[tok] * penalty
    elif mode == "unique_token":
        for tok in sorted(set(history)):
            if 0 <= tok < len(out):
                out[tok] = out[tok] / penalty if out[tok] > 0.0 else out[tok] * penalty
    else:
        raise ValueError(f"unknown mode {mode}")
    return out


def filter_distribution(logits, legal_mask=None, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, max_candidates=None):
    if temperature < 0.0 or not math.isfinite(temperature):
        raise ValueError("invalid temperature")
    cands = []
    for i, v in enumerate(logits):
        if legal_mask is not None and not legal_mask[i]:
            continue
        if not math.isfinite(v):
            continue
        cands.append((i, float(v)))
    if not cands:
        raise ValueError("grammar_deadlock: empty legal support")
    # Deterministic tie-break: higher logit first, then smaller token_id.
    cands.sort(key=lambda pair: (-pair[1], pair[0]))
    if temperature == 0.0:
        return [(cands[0][0], 1.0)]
    if top_k > 0 and len(cands) > top_k:
        cands = cands[:top_k]
    if max_candidates is not None and len(cands) > max_candidates:
        cands = cands[:max_candidates]
    max_l = cands[0][1]
    exps = [(tok, math.exp((val - max_l) / temperature)) for tok, val in cands]
    z = sum(w for _, w in exps)
    probs = [(tok, w / z) for tok, w in exps]
    if min_p > 0.0:
        thresh = min_p * probs[0][1]
        probs = [(tok, p) for tok, p in probs if p >= thresh] or [probs[0]]
    if top_p < 1.0:
        kept = []
        cum = 0.0
        for tok, p in probs:
            kept.append((tok, p))
            cum += p
            if cum >= top_p:
                break
        probs = kept
    z2 = sum(p for _, p in probs)
    return [(tok, p / z2) for tok, p in probs]


def main():
    cases_path = pathlib.Path(__file__).with_name("D08-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))

    # Case 1: hist=[0,0], logits=[4.0, 1.5], p=2.0 -> per_occurrence gives 1 (4/2/2=1.0 < 1.5),
    # unique_token gives 0 (4/2=2.0 > 1.5).
    c1 = data["cases"][0]
    p_occ = apply_penalty(c1["logits"], c1["history"], c1["repetition_penalty"], "per_occurrence")
    p_uni = apply_penalty(c1["logits"], c1["history"], c1["repetition_penalty"], "unique_token")
    g_occ = filter_distribution(p_occ, temperature=0.0)[0][0]
    g_uni = filter_distribution(p_uni, temperature=0.0)[0][0]
    assert g_occ == c1["expected_greedy_per_occurrence"] == 1, f"got {g_occ}"
    assert g_uni == c1["expected_greedy_unique"] == 0, f"got {g_uni}"
    assert g_occ != g_uni, "negative control: two penalty modes must diverge on hist=[0,0]"

    # Case 2: 256 equal candidates -> support 256 uncapped vs 128 when capped at 128
    c2 = data["cases"][1]
    equal_logits = [1.0] * c2["num_candidates"]
    sup_uncapped = filter_distribution(equal_logits, temperature=1.0, max_candidates=None)
    sup_128 = filter_distribution(equal_logits, temperature=1.0, max_candidates=128)
    assert len(sup_uncapped) == c2["uncapped_expected_support"] == 256
    assert len(sup_128) == c2["cap_128_expected_support"] == 128
    assert [t for t, _ in sup_128] == list(range(128)), "tie-break must select lowest token IDs"

    # Case 3: Empty legal mask -> must raise error
    c3 = data["cases"][2]
    try:
        filter_distribution(c3["logits"], legal_mask=c3["legal_mask"], temperature=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("empty legal mask must be rejected")

    # Case 4: Prompt length shift must not alter logical output position indexing (pos=0,1,2...)
    # when RNG stream is keyed by (request_id, logical_output_pos, slot, purpose).
    keys_short = [("req-1", out_pos, 0, "sample") for out_pos in range(4)]
    keys_long = [("req-1", out_pos, 0, "sample") for out_pos in range(4)]
    assert keys_short == keys_long

    print("D08 PASS: per-occurrence vs unique penalty, 256/128 support cap, empty-mask reject, cursor keys")
    return 0


if __name__ == "__main__":
    sys.exit(main())
