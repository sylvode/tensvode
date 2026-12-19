#!/usr/bin/env python3
"""Self-test & integrity verifier for tests/math/oracle/ (B03)."""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

ORACLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ORACLE_DIR))

import oracle_lib  # noqa: E402

FORBIDDEN_IMPORT_SUBSTRINGS = (
    "tensvode",
    "target/debug/tv",
    "target/release/tv",
    "tv-train",
    "subprocess",
)


def verify_no_product_kernel_calls(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith('"') or stripped.startswith("'"):
            continue
        for bad in FORBIDDEN_IMPORT_SUBSTRINGS:
            if bad in stripped:
                raise AssertionError(
                    f"oracle source {path.name} references forbidden product symbol {bad!r}: {stripped}"
                )


def run_cross_algorithm_checks() -> dict[str, object]:
    # 1. exact_int cross-check: closed-form CP boundary vs round-robin enumeration (D19)
    for n, p in [(5, 3), (0, 4), (3, 7), (17, 5)]:
        closed = [(oracle_lib.cp_row_boundary(n, p, r), oracle_lib.cp_row_boundary(n, p, r + 1)) for r in range(p)]
        enum = oracle_lib.cp_row_partition_enumerate(n, p)
        assert closed == enum, f"CP partition mismatch for n={n}, p={p}: {closed} != {enum}"

    # 2. exact_int write-overlap negative control (D01)
    ok_non_overlap, _ = oracle_lib.dense_view_byte_intervals_exact([2, 3], [3, 1], 0, 4)
    ok_overlap, _ = oracle_lib.dense_view_byte_intervals_exact([2, 3], [0, 1], 0, 4)
    assert ok_non_overlap is True and ok_overlap is False

    # 3. exact_rational vs arbitrary_precision_float convergence on strong cancellation (D03)
    xs = [1e8, 1.0, -1e8, 0.25]
    ys = [1.0, 1.0, 1.0, 1.0]
    val_dec, conv = oracle_lib.decimal_dot_with_convergence(xs, ys, prec_low=50, prec_high=80)
    assert conv.converged, f"dot convergence failed: {conv}"
    assert val_dec == Decimal("1.25"), f"expected exact 1.25, got {val_dec}"

    # 4. exact_rational speculative coupling identity (D07)
    p_dist = [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)]
    q_dist = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    marg, rej = oracle_lib.exact_rational_speculative_step(p_dist, q_dist)
    assert marg == p_dist and rej == Fraction(1, 2)

    # 5. analytic vs arbitrary_precision_float on 2^53 and 2^54 shifted equal logits (D04)
    analytic = oracle_lib.analytic_equal_logits_ce_and_grad(2, 0, 1.0)
    for shift in (float(2**53), float(2**54)):
        lsm_60 = oracle_lib.decimal_shifted_log_softmax([shift, shift], 1.0, digits=60)
        lsm_90 = oracle_lib.decimal_shifted_log_softmax([shift, shift], 1.0, digits=90)
        disc_prec = max(abs(a - b) for a, b in zip(lsm_60, lsm_90))
        disc_analytic = max(abs(float(-a) - float(analytic["cross_entropy_nats"])) for a in lsm_90)
        assert disc_prec < Decimal("1e-50"), f"log_softmax precision drift: {disc_prec}"
        assert disc_analytic < 1e-15, f"log_softmax analytic drift: {disc_analytic}"
        assert abs(analytic["grad"][0] - (-0.5)) < 1e-15 and abs(analytic["grad"][1] - 0.5) < 1e-15

    # 6. analytic Adam first step (D15 / M23)
    delta = oracle_lib.analytic_adam_first_step_zero_moments(grad=2.0, lr=0.01, eps=1e-8)
    assert abs(delta - (-0.01 * 2.0 / (2.0 + 1e-8))) < 1e-15

    return {
        "layers_verified": list(oracle_lib.iter_all_layers()),
        "dot_convergence": conv.__dict__,
        "d04_shift_2pow53_2pow54_verified": True,
        "d07_speculative_coupling_exact": True,
        "d19_cp_partition_exact": True,
    }


def verify_index_manifest(index_path: Path) -> dict[str, object]:
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    assert doc["schema"] == "tv.math.oracle.index.v1"
    assert doc["forbids_product_kernel_calls"] is True
    lib_sha = hashlib.sha256((ORACLE_DIR / "oracle_lib.py").read_bytes()).hexdigest()
    assert doc["oracle_lib_sha256"] == lib_sha, (
        f"oracle_lib.py SHA-256 mismatch: manifest={doc['oracle_lib_sha256']} actual={lib_sha}"
    )
    entries = doc["oracles"]
    directions = {e["direction"] for e in entries}
    assert len(directions) == 24, f"expected 24 directions in oracle-index.json, got {len(directions)}"
    for e in entries:
        assert e["primary_layer"] in set(oracle_lib.iter_all_layers())
        assert e["secondary_algorithm"], f"missing secondary_algorithm for {e['oracle_id']}"
        assert e["rounding_or_convergence_note"], f"missing rounding note for {e['oracle_id']}"
    return {
        "oracle_count": len(entries),
        "directions_covered": len(directions),
        "oracle_lib_sha256": lib_sha,
    }


def main() -> int:
    verify_no_product_kernel_calls(ORACLE_DIR / "oracle_lib.py")
    checks = run_cross_algorithm_checks()
    manifest = verify_index_manifest(ORACLE_DIR / "oracle-index.json")
    print(json.dumps({"status": "PASS", "manifest": manifest, "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
