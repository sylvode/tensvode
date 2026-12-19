#!/usr/bin/env python3
"""Independent oracle and negative controls for D20 (Orthogonal global grad-norm reduction)."""

import json
import math
import pathlib
import sys


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D20-cases.json").read_text(encoding="utf-8"))
    c = data["cases"][0]
    # Single-machine reconstructed full vector: [0.0, 4.0, 2.0] (replicated counted ONCE!)
    norm = math.sqrt(c["rank0_shard"] ** 2 + c["rank1_shard"] ** 2 + c["replicated"] ** 2)
    assert abs(norm - math.sqrt(20.0)) < 1e-12
    assert abs(norm - c["expected_global_norm"]) < 1e-12
    coef = c["max_norm"] / norm
    clipped_rep = c["replicated"] * coef
    assert abs(clipped_rep - c["expected_clipped_replicated"]) < 1e-12
    # Negative control: buggy local-zero drop yields sqrt(4)=2.0 != sqrt(20)
    buggy_norm = math.sqrt(0.0 + c["replicated"] ** 2)
    assert abs(buggy_norm - norm) > 2.0

    print("D20 PASS: shard 0+4+rep2 -> sqrt(20), coef=3/sqrt(20), rep->1.3416408, buggy-zero-drop caught")
    return 0


if __name__ == "__main__":
    sys.exit(main())
