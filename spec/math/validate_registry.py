#!/usr/bin/env python3
"""Fail-closed validator and self-test for spec/math/registry.json (B01)."""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

EXPECTED_SCHEMA = "tv.math.registry.v1"
REQUIRED_ENTRY_FIELDS = (
    "direction",
    "op",
    "version",
    "policy",
    "dtype",
    "device_branch",
    "input_types",
    "output_types",
    "dimensions_and_units",
    "allowed_domain",
    "degenerate_inputs",
    "state_machine",
    "rounding",
    "accumulation",
    "masking",
    "reduction",
    "randomness_law",
    "exception_behavior",
    "applicability_conditions",
    "reference_id",
    "threshold_id",
    "missing_evidence_policy",
)
VALID_MISSING_POLICIES = {"fail_closed", "inconclusive", "blocked"}
DIRECTION_RE = re.compile(r"^D(0[1-9]|1[0-9]|2[0-4])$")


class SpecValidationError(ValueError):
    """Raised when a math specification registry violates B01 contracts."""


def validate_registry_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Validates a registry document and returns summary stats or raises SpecValidationError."""
    if not isinstance(doc, dict):
        raise SpecValidationError("registry root must be a JSON object")
    schema = doc.get("schema")
    if schema != EXPECTED_SCHEMA:
        raise SpecValidationError(
            f"unsupported or incompatible schema major version: {schema!r} (expected {EXPECTED_SCHEMA!r})"
        )
    allowed_units = set(doc.get("allowed_units") or [])
    allowed_rounding = set(doc.get("allowed_rounding_modes") or [])
    allowed_randomness = set(doc.get("allowed_randomness_laws") or [])
    if not allowed_units or not allowed_rounding or not allowed_randomness:
        raise SpecValidationError("allowed_units, allowed_rounding_modes, and allowed_randomness_laws must be non-empty")
    if doc.get("missing_evidence_policy") not in {"fail_closed", "block_release"}:
        raise SpecValidationError("top-level missing_evidence_policy must be 'fail_closed' or 'block_release'")

    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        raise SpecValidationError("entries must be a non-empty list")

    seen_keys: set[tuple[str, str, str, str, str]] = set()
    directions: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SpecValidationError(f"entry[{idx}] must be an object")
        for field in REQUIRED_ENTRY_FIELDS:
            val = entry.get(field)
            if val is None or val == "" or (isinstance(val, list) and not val):
                raise SpecValidationError(f"entry[{idx}] missing required field '{field}'")

        direction = str(entry["direction"])
        if not DIRECTION_RE.match(direction):
            raise SpecValidationError(f"entry[{idx}] invalid direction '{direction}'")
        directions.add(direction)

        pk = (
            str(entry["op"]),
            str(entry["version"]),
            str(entry["policy"]),
            str(entry["dtype"]),
            str(entry["device_branch"]),
        )
        if pk in seen_keys:
            raise SpecValidationError(f"duplicate primary key {pk} at entry[{idx}]")
        seen_keys.add(pk)

        if str(entry["rounding"]) not in allowed_rounding:
            raise SpecValidationError(
                f"entry[{idx}] ({pk[0]}) unknown rounding mode '{entry['rounding']}'"
            )
        if str(entry["randomness_law"]) not in allowed_randomness:
            raise SpecValidationError(
                f"entry[{idx}] ({pk[0]}) unknown randomness_law '{entry['randomness_law']}'"
            )
        if str(entry["missing_evidence_policy"]) not in VALID_MISSING_POLICIES:
            raise SpecValidationError(
                f"entry[{idx}] ({pk[0]}) invalid missing_evidence_policy '{entry['missing_evidence_policy']}'"
            )

        for dim in entry["dimensions_and_units"]:
            if not isinstance(dim, dict) or not dim.get("name") or not dim.get("unit"):
                raise SpecValidationError(f"entry[{idx}] malformed dimensions_and_units item")
            if dim["unit"] not in allowed_units:
                raise SpecValidationError(
                    f"entry[{idx}] ({pk[0]}) unknown unit '{dim['unit']}' for dimension '{dim['name']}'"
                )

    return {
        "schema": schema,
        "entry_count": len(entries),
        "unique_primary_keys": len(seen_keys),
        "directions_covered": sorted(directions),
    }


def run_self_test(registry_path: Path) -> None:
    """Runs positive validation and 6 adversarial negative controls."""
    base_doc = json.loads(registry_path.read_text(encoding="utf-8"))
    summary = validate_registry_doc(base_doc)
    assert len(summary["directions_covered"]) == 24, f"expected 24 directions, got {len(summary['directions_covered'])}"

    # 1. Duplicate primary key
    dup = copy.deepcopy(base_doc)
    dup["entries"].append(copy.deepcopy(dup["entries"][0]))
    _expect_reject(dup, "duplicate primary key")

    # 2. Unknown unit
    bad_unit = copy.deepcopy(base_doc)
    bad_unit["entries"][0]["dimensions_and_units"][0]["unit"] = "furlongs_per_fortnight"
    _expect_reject(bad_unit, "unknown unit")

    # 3. Missing rounding semantics
    no_round = copy.deepcopy(base_doc)
    no_round["entries"][0]["rounding"] = ""
    _expect_reject(no_round, "missing required field 'rounding'")

    # 4. Missing randomness semantics
    no_rand = copy.deepcopy(base_doc)
    no_rand["entries"][0]["randomness_law"] = ""
    _expect_reject(no_rand, "missing required field 'randomness_law'")

    # 5. Incompatible major schema version
    bad_schema = copy.deepcopy(base_doc)
    bad_schema["schema"] = "tv.math.registry.v2"
    _expect_reject(bad_schema, "incompatible schema")

    # 6. Invalid missing_evidence_policy
    bad_pol = copy.deepcopy(base_doc)
    bad_pol["entries"][0]["missing_evidence_policy"] = "assume_pass"
    _expect_reject(bad_pol, "invalid missing_evidence_policy")

    print(
        json.dumps(
            {
                "status": "PASS",
                "summary": summary,
                "negative_controls_rejected": 6,
            },
            indent=2,
        )
    )


def _expect_reject(doc: dict[str, Any], expected_substr: str) -> None:
    try:
        validate_registry_doc(doc)
    except SpecValidationError as exc:
        if expected_substr not in str(exc):
            raise AssertionError(f"expected error containing {expected_substr!r}, got {exc!r}") from exc
        return
    raise AssertionError(f"negative control {expected_substr!r} unexpectedly passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Tensvode spec/math/registry.json (B01).")
    parser.add_argument(
        "--registry",
        default=str(Path(__file__).with_name("registry.json")),
        help="Path to registry.json",
    )
    parser.add_argument("--self-test", action="store_true", help="Run positive + 6 negative controls")
    args = parser.parse_args()
    path = Path(args.registry)
    if args.self_test:
        run_self_test(path)
        return 0
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(validate_registry_doc(doc), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
