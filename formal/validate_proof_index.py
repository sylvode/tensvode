#!/usr/bin/env python3
"""Fail-closed validator and self-test for formal/proof-index.json (B06)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

EXPECTED_SCHEMA = "tv.math.proof_index.v1"
VALID_EVIDENCE_LEVELS = {
    "local_lean_prototype_replayable",
    "paperlib_leanchecker_replayed",
    "source_checked_only",
}
EXPECTED_REPLAYED_UPSTREAM = {"M10", "M23"}


class ProofIndexError(ValueError):
    """Raised when formal/proof-index.json violates B06 provenance rules."""


def validate_proof_index(doc: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    if doc.get("schema") != EXPECTED_SCHEMA:
        raise ProofIndexError(f"unsupported schema: {doc.get('schema')!r}")
    if doc.get("zero_lean_runtime_dependency") is not True:
        raise ProofIndexError("zero_lean_runtime_dependency must be true")

    local_files = doc.get("local_tv_proofs")
    if not isinstance(local_files, list) or len(local_files) != 3:
        raise ProofIndexError("local_tv_proofs must list exactly 3 local Lean files")
    for item in local_files:
        rel = item.get("path", "")
        full = repo_root / rel
        if not full.is_file():
            raise ProofIndexError(f"missing local Lean proof file: {rel}")
        actual_sha = hashlib.sha256(full.read_bytes()).hexdigest()
        if item.get("sha256") != actual_sha:
            raise ProofIndexError(f"SHA-256 mismatch for local Lean file {rel}")
        if item.get("evidence_level") != "local_lean_prototype_replayable":
            raise ProofIndexError(f"invalid evidence_level for local proof {rel}")
        if item.get("certifies_implementation") is not False:
            raise ProofIndexError(f"local model proof {rel} must not claim certifies_implementation=true")

    entries = doc.get("math_30_catalog")
    if not isinstance(entries, list) or len(entries) != 30:
        raise ProofIndexError(f"math_30_catalog must contain exactly 30 entries, found {len(entries or [])}")

    seen_ids: set[str] = set()
    replayed_ids: set[str] = set()
    source_only_count = 0
    for entry in entries:
        mid = entry.get("id")
        if not mid or mid in seen_ids:
            raise ProofIndexError(f"duplicate or missing Math-30 id: {mid!r}")
        seen_ids.add(mid)
        level = entry.get("evidence_level")
        if level not in VALID_EVIDENCE_LEVELS:
            raise ProofIndexError(f"{mid}: unknown evidence_level {level!r}")
        if level == "paperlib_leanchecker_replayed":
            replayed_ids.add(mid)
        elif level == "source_checked_only":
            source_only_count += 1
        if entry.get("certifies_implementation") is not False:
            raise ProofIndexError(f"{mid}: unproven runtime premises cannot set certifies_implementation=true")
        for req in (
            "declaration_name",
            "source_library",
            "pinned_commit",
            "source_path",
            "applicable_premises",
            "field_parameter_mapping",
            "proof_boundary",
        ):
            val = entry.get(req)
            if not val:
                raise ProofIndexError(f"{mid}: missing required field '{req}'")
        if not isinstance(entry["field_parameter_mapping"], dict) or not entry["field_parameter_mapping"].get("target_symbols"):
            raise ProofIndexError(f"{mid}: field_parameter_mapping must include non-empty target_symbols")

    if replayed_ids != EXPECTED_REPLAYED_UPSTREAM:
        raise ProofIndexError(
            f"replayed upstream set {sorted(replayed_ids)} != expected {sorted(EXPECTED_REPLAYED_UPSTREAM)}"
        )

    return {
        "schema": doc["schema"],
        "local_tv_proofs": len(local_files),
        "math_30_total": len(entries),
        "paperlib_replayed": sorted(replayed_ids),
        "source_checked_only": source_only_count,
    }


def _expect_reject(doc: dict[str, Any], repo_root: Path, substr: str) -> None:
    try:
        validate_proof_index(doc, repo_root)
    except ProofIndexError as exc:
        if substr not in str(exc):
            raise AssertionError(f"expected error containing {substr!r}, got {exc!r}") from exc
        return
    raise AssertionError(f"negative control {substr!r} unexpectedly passed")


def run_self_test(index_path: Path, repo_root: Path) -> None:
    base = json.loads(index_path.read_text(encoding="utf-8"))
    summary = validate_proof_index(base, repo_root)

    # 1. Unproven premise claiming certifies_implementation=true -> REJECT
    bad_cert = copy.deepcopy(base)
    bad_cert["math_30_catalog"][0]["certifies_implementation"] = True
    _expect_reject(bad_cert, repo_root, "certifies_implementation")

    # 2. Promoting source_checked_only entry to replayed -> REJECT
    bad_promo = copy.deepcopy(base)
    bad_promo["math_30_catalog"][0]["evidence_level"] = "paperlib_leanchecker_replayed"
    _expect_reject(bad_promo, repo_root, "replayed upstream set")

    # 3. Missing local Lean file -> REJECT
    bad_file = copy.deepcopy(base)
    bad_file["local_tv_proofs"][0]["path"] = "formal/tv/DoesNotExist.lean"
    _expect_reject(bad_file, repo_root, "missing local Lean proof file")

    # 4. Missing field_parameter_mapping target_symbols -> REJECT
    bad_map = copy.deepcopy(base)
    bad_map["math_30_catalog"][5]["field_parameter_mapping"]["target_symbols"] = []
    _expect_reject(bad_map, repo_root, "field_parameter_mapping")

    print(json.dumps({"status": "PASS", "summary": summary, "negative_controls_rejected": 4}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate formal/proof-index.json (B06).")
    parser.add_argument("--index", default=str(Path(__file__).with_name("proof-index.json")))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    index_path = Path(args.index).resolve()
    repo_root = index_path.parent.parent
    if args.self_test:
        run_self_test(index_path, repo_root)
        return 0
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    print(json.dumps(validate_proof_index(doc, repo_root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
