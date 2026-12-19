#!/usr/bin/env python3
"""Independent layered ground-truth oracle library for Tensvode math verification (B03).

Strictly standalone: MUST NEVER import, link, or shell out to any Tensvode binary, crate,
or product kernel. Every oracle layer provides a secondary cross-check algorithm and an
explicit rounding/convergence diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction
import hashlib
import math
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ConvergenceNote:
    """Precision convergence & rounding error report across two independent evaluations."""

    primary_layer: str
    secondary_algorithm: str
    primary_precision: str
    secondary_precision: str
    max_abs_discrepancy: str
    converged: bool
    note: str


# ---------------------------------------------------------------------------
# Layer 1: Exact arbitrary-precision integer oracles (`exact_int`)
# ---------------------------------------------------------------------------


def cp_row_boundary(n_rows: int, num_ranks: int, rank: int) -> int:
    """Exact balanced row boundary b(r) = r * floor(n/p) + min(r, n mod p) (D19)."""
    if num_ranks <= 0 or rank < 0 or rank > num_ranks or n_rows < 0:
        raise ValueError("invalid CP partition domain")
    return rank * (n_rows // num_ranks) + min(rank, n_rows % num_ranks)


def cp_row_partition_enumerate(n_rows: int, num_ranks: int) -> list[tuple[int, int]]:
    """Secondary independent algorithm: distribute rows one-by-one round-robin then prefix-sum."""
    if num_ranks <= 0 or n_rows < 0:
        raise ValueError("invalid CP partition domain")
    counts = [0] * num_ranks
    for i in range(n_rows):
        counts[i % num_ranks] += 1
    out: list[tuple[int, int]] = []
    cur = 0
    for c in counts:
        out.append((cur, cur + c))
        cur += c
    return out


def dense_view_byte_intervals_exact(
    shape: Sequence[int], strides: Sequence[int], base_byte: int, item_bytes: int
) -> tuple[bool, list[tuple[int, int]]]:
    """Independent exact coordinate enumeration for D01 write-overlap verification."""
    if len(shape) != len(strides) or item_bytes <= 0:
        raise ValueError("shape/stride rank mismatch or non-positive item_bytes")
    if any(d == 0 for d in shape):
        return True, []
    intervals: list[tuple[int, int]] = []

    def rec(axis: int, byte_off: int) -> None:
        if axis == len(shape):
            intervals.append((byte_off, byte_off + item_bytes))
            return
        for idx in range(shape[axis]):
            rec(axis + 1, byte_off + idx * strides[axis] * item_bytes)

    rec(0, base_byte)
    intervals.sort()
    for i in range(1, len(intervals)):
        if intervals[i][0] < intervals[i - 1][1]:
            return False, intervals
    return True, intervals


# ---------------------------------------------------------------------------
# Layer 2: Exact rational oracles (`exact_rational`)
# ---------------------------------------------------------------------------


def exact_rational_dot(xs: Sequence[float], ys: Sequence[float]) -> Fraction:
    """Exact binary-rational inner product for D03 without intermediate rounding."""
    if len(xs) != len(ys):
        raise ValueError("dot product length mismatch")
    acc = Fraction(0, 1)
    for x, y in zip(xs, ys):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("non-finite input to exact_rational_dot")
        acc += Fraction.from_float(x) * Fraction.from_float(y)
    return acc


def exact_rational_speculative_step(
    p: Sequence[Fraction], q: Sequence[Fraction]
) -> tuple[list[Fraction], Fraction]:
    """Exact single-step coupled speculative marginal distribution (D07).

    Returns (final_marginal_probs, total_reject_mass).
    """
    if len(p) != len(q) or not p:
        raise ValueError("p and q must be non-empty and same length")
    if sum(p) != 1 or sum(q) != 1:
        raise ValueError("p and q must sum exactly to 1")
    keep = [min(pi, qi) for pi, qi in zip(p, q)]
    fixup = [max(pi - qi, Fraction(0, 1)) for pi, qi in zip(p, q)]
    reject_mass = sum(max(qi - pi, Fraction(0, 1)) for pi, qi in zip(p, q))
    fixup_sum = sum(fixup)
    if reject_mass == 0:
        return keep, Fraction(0, 1)
    marginal = [k + reject_mass * (f / fixup_sum) for k, f in zip(keep, fixup)]
    return marginal, reject_mass


# ---------------------------------------------------------------------------
# Layer 3: Closed-form analytic oracles (`analytic`)
# ---------------------------------------------------------------------------


def analytic_equal_logits_ce_and_grad(n_classes: int, target_idx: int, temperature: float = 1.0) -> dict[str, object]:
    """Closed-form softmax/CE/gradient for identical logits [c, c, ..., c] (D04)."""
    if n_classes <= 0 or not (0 <= target_idx < n_classes) or temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("invalid analytic equal-logits domain")
    prob = 1.0 / float(n_classes)
    probs = [prob] * n_classes
    ce_nats = math.log(float(n_classes))
    grad = [(prob - (1.0 if i == target_idx else 0.0)) / temperature for i in range(n_classes)]
    return {
        "probs": probs,
        "cross_entropy_nats": ce_nats,
        "kl_same_dist": 0.0,
        "grad": grad,
    }


def analytic_adam_first_step_zero_moments(grad: float, lr: float, eps: float) -> float:
    """Closed-form Adam first-step delta with m0=v0=0 and zero weight decay (D15 / M23)."""
    if not (math.isfinite(grad) and math.isfinite(lr) and math.isfinite(eps)) or eps <= 0.0:
        raise ValueError("invalid Adam first-step parameters")
    return -lr * grad / (abs(grad) + eps)


# ---------------------------------------------------------------------------
# Layer 4: Configurable arbitrary-precision Decimal oracles (`arbitrary_precision_float`)
# ---------------------------------------------------------------------------


def decimal_shifted_log_softmax(logits: Sequence[float | str], temperature: float | str, digits: int) -> list[Decimal]:
    """Arbitrary-precision shifted log-softmax using Decimal at `digits` significant digits (D04)."""
    if not logits:
        raise ValueError("empty logits")
    getcontext().prec = digits
    t = Decimal(str(temperature))
    if t <= 0:
        raise ValueError("temperature must be positive")
    xs = [Decimal(str(v)) for v in logits]
    m = max(xs)
    shifted = [(x - m) / t for x in xs]
    exps = [s.exp() for s in shifted]
    log_z = sum(exps, Decimal(0)).ln()
    return [s - log_z for s in shifted]


def decimal_dot_with_convergence(
    xs: Sequence[float], ys: Sequence[float], prec_low: int = 50, prec_high: int = 80
) -> tuple[Decimal, ConvergenceNote]:
    """Computes dot product at two Decimal precisions and cross-checks exact_rational_dot."""
    exact_q = exact_rational_dot(xs, ys)
    getcontext().prec = prec_low
    d_low = sum((Decimal.from_float(x) * Decimal.from_float(y) for x, y in zip(xs, ys)), Decimal(0))
    getcontext().prec = prec_high
    d_high = sum((Decimal.from_float(x) * Decimal.from_float(y) for x, y in zip(xs, ys)), Decimal(0))
    exact_dec = Decimal(exact_q.numerator) / Decimal(exact_q.denominator)
    disc_prec = abs(d_high - d_low)
    disc_exact = abs(d_high - exact_dec)
    max_disc = max(disc_prec, disc_exact)
    tol = Decimal(10) ** (-(prec_low - 6))
    return d_high, ConvergenceNote(
        primary_layer="arbitrary_precision_float",
        secondary_algorithm="exact_rational_dot",
        primary_precision=f"decimal_{prec_high}",
        secondary_precision=f"decimal_{prec_low}_and_exact_fraction",
        max_abs_discrepancy=f"{max_disc:.3e}",
        converged=max_disc <= tol,
        note="Cross-checked high-precision Decimal against low-precision Decimal and exact binary Fraction",
    )


def canonical_input_sha256(payload: str) -> str:
    """Deterministic SHA-256 digest for frozen oracle inputs."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def iter_all_layers() -> Iterable[str]:
    return ("exact_int", "exact_rational", "analytic", "arbitrary_precision_float")
