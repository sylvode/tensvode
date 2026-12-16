#!/usr/bin/env python3
"""Exact pure-integer verifier for the 96 GiB infeasible golden counterexample (spec section 8.3, V02).

Proves that counting the per-512-group u32 popcnt rank index (33,177,600 B) pushes the total
resident memory from 103,052,298,159 B (below 96 GiB) to 103,085,475,759 B, exceeding the
hard 96 GiB ceiling (103,079,215,104 B) by exactly 6,260,655 B (ProvenInfeasible, exit 61).
"""
from __future__ import annotations

import argparse
import json
import sys

GIB = 1 << 30
LAYERS = 40
ROUTED_EXPERTS_PER_LAYER = 384
PROJECTIONS_PER_EXPERT = 3
HIDDEN_DIM = 5120
INTERMEDIATE_DIM = 2304

GROUP_SIZE = 128
BASE_BYTES_PER_GROUP = 18
RANK_STRIDE_GROUPS = 512
RANK_ENTRY_BYTES = 4
FIXED_GIB_NUMERATOR = 1717
FIXED_GIB_DENOMINATOR = 100
CEILING_GIB = 96


def compute_ledger() -> dict[str, int | bool | str]:
    """Compute every byte term in exact integer arithmetic and assert every invariant."""
    total_projections = LAYERS * ROUTED_EXPERTS_PER_LAYER * PROJECTIONS_PER_EXPERT
    assert total_projections == 46_080, total_projections

    total_scalars = total_projections * HIDDEN_DIM * INTERMEDIATE_DIM
    assert total_scalars == 543_581_798_400, total_scalars

    assert total_scalars % GROUP_SIZE == 0
    total_groups = total_scalars // GROUP_SIZE
    assert total_groups == 4_246_732_800, total_groups

    base_bytes = total_groups * BASE_BYTES_PER_GROUP
    assert base_bytes == 76_441_190_400, base_bytes

    assert base_bytes % 10 == 0
    sparse_residual_bytes = base_bytes // 10
    assert sparse_residual_bytes == 7_644_119_040, sparse_residual_bytes

    assert total_groups % 8 == 0
    bitmap_bytes = total_groups // 8
    assert bitmap_bytes == 530_841_600, bitmap_bytes

    assert total_groups % RANK_STRIDE_GROUPS == 0
    rank_blocks = total_groups // RANK_STRIDE_GROUPS
    assert rank_blocks == 8_294_400, rank_blocks

    rank_index_bytes = rank_blocks * RANK_ENTRY_BYTES
    assert rank_index_bytes == 33_177_600, rank_index_bytes

    # Exact integer ceiling of 17.17 * 2^30 without floating-point rounding drift.
    fixed_bytes = (
        FIXED_GIB_NUMERATOR * GIB + FIXED_GIB_DENOMINATOR - 1
    ) // FIXED_GIB_DENOMINATOR
    assert fixed_bytes == 18_436_147_119, fixed_bytes

    total_without_rank_bytes = (
        base_bytes + sparse_residual_bytes + bitmap_bytes + fixed_bytes
    )
    assert total_without_rank_bytes == 103_052_298_159, total_without_rank_bytes

    total_with_rank_bytes = total_without_rank_bytes + rank_index_bytes
    assert total_with_rank_bytes == 103_085_475_759, total_with_rank_bytes

    ceiling_bytes = CEILING_GIB * GIB
    assert ceiling_bytes == 103_079_215_104, ceiling_bytes

    apparent_surplus_without_rank = ceiling_bytes - total_without_rank_bytes
    assert apparent_surplus_without_rank == 26_916_945, apparent_surplus_without_rank

    deficit_bytes = total_with_rank_bytes - ceiling_bytes
    assert deficit_bytes == 6_260_655, deficit_bytes
    assert total_without_rank_bytes < ceiling_bytes < total_with_rank_bytes

    return {
        "total_projections": total_projections,
        "total_scalars": total_scalars,
        "group_size": GROUP_SIZE,
        "total_groups": total_groups,
        "base_bytes": base_bytes,
        "sparse_residual_bytes": sparse_residual_bytes,
        "bitmap_bytes": bitmap_bytes,
        "rank_blocks": rank_blocks,
        "rank_index_bytes": rank_index_bytes,
        "fixed_bytes": fixed_bytes,
        "total_without_rank_bytes": total_without_rank_bytes,
        "total_with_rank_bytes": total_with_rank_bytes,
        "ceiling_96gib_bytes": ceiling_bytes,
        "apparent_surplus_without_rank_bytes": apparent_surplus_without_rank,
        "deficit_bytes": deficit_bytes,
        "expected_outcome": "ProvenInfeasible",
        "expected_exit_code": 61,
        "verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify exact integer byte accounting for the 96 GiB counterexample."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the verified ledger as canonical JSON.",
    )
    args = parser.parse_args(argv)

    ledger = compute_ledger()
    if args.json:
        print(json.dumps(ledger, indent=2, sort_keys=True))
    else:
        print(
            "96 GiB ledger verified: "
            f"without_rank={ledger['total_without_rank_bytes']:,} B "
            f"(< ceiling {ledger['ceiling_96gib_bytes']:,} B), "
            f"with_rank={ledger['total_with_rank_bytes']:,} B, "
            f"exact_deficit={ledger['deficit_bytes']:,} B "
            "(ProvenInfeasible / exit 61)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
