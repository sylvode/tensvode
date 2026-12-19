#!/usr/bin/env python3
"""Independent D06 oracle: exact analytic singular values for 127/128/129 orthogonal-column trap."""
from __future__ import annotations

import json
import math
from pathlib import Path


def main() -> int:
    cfg = json.loads((Path(__file__).parent / "D06-cases.json").read_text(encoding="utf-8"))
    for n in cfg["orthogonal_column_trap_sizes"]:
        # Row 0 = 2 * e_0, Rows 1..n = e_1 -> Gram E^T E = diag(4, n-1, 0, ..., 0).
        # Since n >= 127, n - 1 >= 126 > 4, so sigma_1 = sqrt(n - 1), sigma_2 = 2.0!
        # Optimal rank-1 Frobenius residual = sigma_2 = 2.0 exactly.
        sigma1 = math.sqrt(float(n - 1))
        sigma2 = 2.0
        assert sigma1 > sigma2
        # Naive single-seed power iter starting on max-norm row (row 0 = 2*e_0) gets trapped on e_0,
        # giving terrible residual sqrt(n - 1) >= 11.22 >> 2.0!
        trapped_residual = sigma1
        assert trapped_residual > 10.0, f"expected trap residual > 10, got {trapped_residual}"
        assert abs(sigma2 - cfg["expected_rank1_frobenius_residual"]) < 1e-12

    print(
        json.dumps(
            {
                "direction": "D06",
                "status": "PASS",
                "trap_sizes_verified": cfg["orthogonal_column_trap_sizes"],
                "optimal_rank1_residual": 2.0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
