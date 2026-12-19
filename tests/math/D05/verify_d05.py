#!/usr/bin/env python3
"""Independent D05 oracle: direct activation-error + damping-penalty GPTQ trace verification."""
from __future__ import annotations

import json
import math
from pathlib import Path


def direct_gptq_objective(
    w: list[list[float]],
    q: list[list[float]],
    x: list[list[float]],
    damp_ratio: float,
) -> tuple[float, float, float]:
    n_samples = len(x)
    cols = len(x[0])
    rows = len(w)
    e = [[w[r][c] - q[r][c] for c in range(cols)] for r in range(rows)]

    # Direct activation output error (1/n) * ||X E^T||_F^2
    act_loss = 0.0
    for s in range(n_samples):
        for r in range(rows):
            dot = sum(x[s][c] * e[r][c] for c in range(cols))
            act_loss += dot * dot
    act_loss /= n_samples

    # Mean diagonal of raw Hessian H_raw = (1/n) X^T X
    diag = [sum(x[s][c] * x[s][c] for s in range(n_samples)) / n_samples for c in range(cols)]
    lam = damp_ratio * (sum(diag) / cols)
    frob_sq = sum(e[r][c] * e[r][c] for r in range(rows) for c in range(cols))
    damp_penalty = lam * frob_sq

    # Independent explicit trace tr(E H_damped E^T)
    h_damped = [
        [
            sum(x[s][i] * x[s][j] for s in range(n_samples)) / n_samples + (lam if i == j else 0.0)
            for j in range(cols)
        ]
        for i in range(cols)
    ]
    trace_val = 0.0
    for r in range(rows):
        for i in range(cols):
            for j in range(cols):
                trace_val += e[r][i] * h_damped[i][j] * e[r][j]
    return act_loss, damp_penalty, trace_val


def main() -> int:
    cases = json.loads((Path(__file__).parent / "D05-cases.json").read_text(encoding="utf-8"))["cases"]
    for c in cases:
        w = c["weights"]
        x = c["activations"]
        # Quantize symmetrically to 4-bit [-7, 7] per row as independent test Q
        q = []
        for row in w:
            amax = max(abs(v) for v in row)
            s = amax / 7.0 if amax > 0 else 1.0
            q.append([round(v / s) * s for v in row])
        act_loss, damp_pen, trace_val = direct_gptq_objective(w, q, x, c["damp_ratio"])
        assert math.isfinite(act_loss) and act_loss >= 0.0
        assert math.isfinite(damp_pen) and damp_pen >= 0.0
        assert abs((act_loss + damp_pen) - trace_val) < 1e-11 * (1.0 + trace_val), (
            f"D05 identity mismatch on {c['id']}: {act_loss} + {damp_pen} != {trace_val}"
        )

    print(json.dumps({"direction": "D05", "status": "PASS", "cases_verified": len(cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
