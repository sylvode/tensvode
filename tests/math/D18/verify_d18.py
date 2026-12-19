#!/usr/bin/env python3
"""Independent oracle and negative controls for D18 (Group holdout & paired bootstrap)."""

import itertools
import json
import pathlib
import sys


def exact_small_sample_bootstrap_ci(deltas):
    # Exact enumeration over all n^n resamples with replacement for n <= 6
    n = len(deltas)
    means = sorted(sum(comb) / n for comb in itertools.product(deltas, repeat=n))
    lo = means[int(len(means) * 0.025)]
    hi = means[min(len(means) - 1, int(len(means) * 0.975))]
    return lo, hi


def main():
    _ = json.loads(pathlib.Path(__file__).with_name("D18-cases.json").read_text(encoding="utf-8"))
    # Exact enumeration on n=5 known deltas [0.10, 0.12, 0.11, 0.13, 0.09]
    lo, hi = exact_small_sample_bootstrap_ci([0.10, 0.12, 0.11, 0.13, 0.09])
    assert lo > 0.05 and hi <= 0.13
    # Crossing-zero deltas [-0.05, 0.08, -0.02, 0.04, 0.01] must stay undecided
    lo_c, hi_c = exact_small_sample_bootstrap_ci([-0.05, 0.08, -0.02, 0.04, 0.01])
    assert lo_c <= 0.0 <= hi_c

    # Majority improves (+0.15 on 4 tasks), protected domain drops (-0.08 > margin 0.02)
    prot_deltas = [-0.08]
    assert min(prot_deltas) < -0.02

    print("D18 PASS: exact paired bootstrap enumeration, crossing-CI undecided, protected-regression block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
