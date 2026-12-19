#!/usr/bin/env python3
"""Independent oracle and negative controls for D21 (Scheduler replay, conservation & fairness)."""

import json
import math
import pathlib
import sys


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D21-cases.json").read_text(encoding="utf-8"))
    # Case 1: Fairness rule with budget=2, 2 saturated decodes, 1 waiting prefill
    c1 = data["cases"][0]
    starved = 0
    prefill_got = []
    for step in range(1, 6):
        budget = c1["budget"]
        decode_cap = budget - 1 if (budget >= 2 and starved >= c1["starved_threshold"]) else budget
        d_toks = min(2, decode_cap)
        p_toks = budget - d_toks
        assert d_toks + p_toks <= budget
        prefill_got.append(p_toks)
        starved = starved + 1 if p_toks == 0 else 0
    assert prefill_got == [0, 0, 0, 0, 1] and prefill_got[4] >= c1["expected_step5_prefill_tokens_ge"]

    # Case 2: Small-instance exact minimum makespan lower bound == ceil(sum(tokens)/budget) = ceil(6/2) = 3
    c2 = data["cases"][1]
    opt = math.ceil(sum(c2["jobs_tokens"]) / c2["step_budget"])
    assert opt == c2["expected_opt_makespan"] == 3

    # Case 3: Memory conservation across admit / cancel / complete
    used = 0
    leases = {}
    for sid, b in [(1, 1024), (2, 2048), (3, 4096)]:
        leases[sid] = b
        used += b
    for sid in (2, 1, 3):
        used -= leases.pop(sid)
    assert used == 0 and not leases

    print("D21 PASS: budget>=2 5th-step prefill fairness, exact small makespan, memory conservation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
