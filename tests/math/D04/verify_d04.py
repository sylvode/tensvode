#!/usr/bin/env python3
"""Independent analytic + arbitrary-precision Decimal oracle for D04 (never calls TV kernels)."""
from __future__ import annotations

from decimal import Decimal
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
import oracle_lib  # noqa: E402


def main() -> int:
    for shift in (float(1 << 53), float(1 << 54)):
        # Prove old unshifted lse = max_l + ln(2) loses ln(2) in IEEE-754 f64
        old_lse = shift + math.log(2.0)
        assert old_lse == shift, f"expected IEEE-754 absorption at shift={shift}"
        assert math.exp(shift - old_lse) == 1.0

        # Independent analytic + 60/90-digit Decimal shifted log-softmax
        analytic = oracle_lib.analytic_equal_logits_ce_and_grad(2, 0, 1.0)
        lsm_60 = oracle_lib.decimal_shifted_log_softmax([shift, shift], 1.0, digits=60)
        lsm_90 = oracle_lib.decimal_shifted_log_softmax([shift, shift], 1.0, digits=90)
        assert max(abs(a - b) for a, b in zip(lsm_60, lsm_90)) < Decimal("1e-50")
        probs = [float(x.exp()) for x in lsm_90]
        assert abs(sum(probs) - 1.0) < 1e-15
        assert all(abs(p - 0.5) < 1e-15 for p in probs)
        assert abs(float(-lsm_90[0]) - analytic["cross_entropy_nats"]) < 1e-15
        assert analytic["grad"] == [-0.5, 0.5]
        assert analytic["kl_same_dist"] == 0.0

    print(json.dumps({"direction": "D04", "status": "PASS", "shifts_verified": ["2^53", "2^54"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
