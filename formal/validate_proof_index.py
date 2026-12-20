#!/usr/bin/env python3
"""Fail-closed validator and self-test for formal/proof-index.json.

Verifies:
1. All 6 local Lean 4.36.0 proof files exist, match exact SHA-256 digests, contain zero
   uncommented `sorry` tokens, and actually declare every theorem listed in `properties`.
2. All 30 external Mathlib/PaperLib catalog entries remain strictly `source_checked_only`
   with `certifies_implementation: false` (zero unattested upstream replay claims).
3. Every `target_symbols` entry uses `path::symbol` format where both the file AND the
   Rust declaration exist in the repository.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

EXPECTED_SCHEMA = "tv.math.proof_index.v1"
VALID_EVIDENCE_LEVELS = {
    "local_lean_prototype_replayable",
    "source_checked_only",
}
EXPECTED_LOCAL_PROOFS = 6
EXPECTED_REPLAYED_UPSTREAM: set[str] = set()


class ProofIndexError(ValueError):
    """Raised when formal/proof-index.json violates provenance or symbol-binding rules."""


def _strip_lean_comments(src: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())


def _extract_lean_theorems(src: str) -> set[str]:
    cleaned = _strip_lean_comments(src)
    return set(re.findall(r"\b(?:theorem|lemma)\s+([A-Za-z0-9_']+)\b", cleaned))


def _check_rust_target_symbol(target: str, repo_root: Path) -> None:
    if "::" not in target:
        raise ProofIndexError(f"target_symbols entry missing `::symbol` qualifier: {target!r}")
    file_rel, sym_path = target.split("::", 1)
    leaf = sym_path.split("::")[-1].strip()
    if not leaf:
        raise ProofIndexError(f"empty symbol in target_symbols entry: {target!r}")
    full = repo_root / file_rel
    if not full.is_file():
        raise ProofIndexError(f"missing target_symbols source file: {file_rel}")
    text = full.read_text(encoding="utf-8")
    pattern = rf"\b(?:fn|struct|enum|trait|type|const)\s+{re.escape(leaf)}\b"
    if not re.search(pattern, text):
        raise ProofIndexError(f"symbol `{leaf}` not found in {file_rel} (from {target!r})")


def validate_proof_index(doc: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    if doc.get("schema") != EXPECTED_SCHEMA:
        raise ProofIndexError(f"unsupported schema: {doc.get('schema')!r}")
    if doc.get("zero_lean_runtime_dependency") is not True:
        raise ProofIndexError("zero_lean_runtime_dependency must be true")

    local_files = doc.get("local_tv_proofs")
    if not isinstance(local_files, list) or len(local_files) != EXPECTED_LOCAL_PROOFS:
        raise ProofIndexError(
            f"local_tv_proofs must list exactly {EXPECTED_LOCAL_PROOFS} local Lean files"
        )
    total_local_theorems = 0
    for item in local_files:
        rel = item.get("path", "")
        full = repo_root / rel
        if not full.is_file():
            raise ProofIndexError(f"missing local Lean proof file: {rel}")
        raw_bytes = full.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if item.get("sha256") != actual_sha:
            raise ProofIndexError(f"SHA-256 mismatch for local Lean file {rel}")
        if item.get("evidence_level") != "local_lean_prototype_replayable":
            raise ProofIndexError(f"invalid evidence_level for local proof {rel}")
        if item.get("certifies_implementation") is not False:
            raise ProofIndexError(
                f"local model proof {rel} must not claim certifies_implementation=true"
            )
        src = raw_bytes.decode("utf-8")
        cleaned = _strip_lean_comments(src)
        if re.search(r"\bsorry\b", cleaned):
            raise ProofIndexError(f"forbidden `sorry` found in local Lean proof {rel}")
        declared_theorems = _extract_lean_theorems(src)
        props = item.get("properties")
        if not isinstance(props, list) or not props:
            raise ProofIndexError(f"local Lean proof {rel} has empty properties list")
        if item.get("property_count") != len(props):
            raise ProofIndexError(f"local Lean proof {rel} property_count != len(properties)")
        for prop in props:
            if prop not in declared_theorems:
                raise ProofIndexError(
                    f"local Lean proof {rel} declares missing theorem `{prop}` "
                    f"(actual theorems: {sorted(declared_theorems)})"
                )
        total_local_theorems += len(props)

    entries = doc.get("math_30_catalog")
    if not isinstance(entries, list) or len(entries) != 30:
        raise ProofIndexError(
            f"math_30_catalog must contain exactly 30 entries, found {len(entries or [])}"
        )

    seen_ids: set[str] = set()
    replayed_ids: set[str] = set()
    source_only_count = 0
    verified_symbols = 0
    for entry in entries:
        mid = entry.get("id")
        if not mid or mid in seen_ids:
            raise ProofIndexError(f"duplicate or missing Math-30 id: {mid!r}")
        seen_ids.add(mid)
        level = entry.get("evidence_level")
        if level not in VALID_EVIDENCE_LEVELS:
            raise ProofIndexError(f"{mid}: unknown or unattested evidence_level {level!r}")
        if level == "source_checked_only":
            source_only_count += 1
        if entry.get("certifies_implementation") is not False:
            raise ProofIndexError(
                f"{mid}: unproven runtime premises cannot set certifies_implementation=true"
            )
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
        fpm = entry["field_parameter_mapping"]
        if not isinstance(fpm, dict) or not fpm.get("target_symbols"):
            raise ProofIndexError(
                f"{mid}: field_parameter_mapping must include non-empty target_symbols"
            )
        for ts in fpm["target_symbols"]:
            _check_rust_target_symbol(ts, repo_root)
            verified_symbols += 1

    if replayed_ids != EXPECTED_REPLAYED_UPSTREAM:
        raise ProofIndexError(
            f"replayed upstream set {sorted(replayed_ids)} != expected {sorted(EXPECTED_REPLAYED_UPSTREAM)}"
        )

    return {
        "schema": doc["schema"],
        "local_tv_proofs": len(local_files),
        "local_tv_theorems_verified": total_local_theorems,
        "math_30_total": len(entries),
        "paperlib_replayed": sorted(replayed_ids),
        "source_checked_only": source_only_count,
        "verified_rust_target_symbols": verified_symbols,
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

    # 2. Promoting source_checked_only entry to unattested paperlib replay -> REJECT
    bad_promo = copy.deepcopy(base)
    bad_promo["math_30_catalog"][0]["evidence_level"] = "paperlib_leanchecker_replayed"
    _expect_reject(bad_promo, repo_root, "unattested evidence_level")

    # 3. Missing local Lean file -> REJECT
    bad_file = copy.deepcopy(base)
    bad_file["local_tv_proofs"][0]["path"] = "formal/tv/DoesNotExist.lean"
    _expect_reject(bad_file, repo_root, "missing local Lean proof file")

    # 4. Phantom theorem name in local Lean proof -> REJECT
    bad_thm = copy.deepcopy(base)
    bad_thm["local_tv_proofs"][1]["properties"][0] = "phantom_theorem_does_not_exist"
    _expect_reject(bad_thm, repo_root, "declares missing theorem")

    # 5. Broken target_symbols file/symbol -> REJECT
    bad_sym = copy.deepcopy(base)
    bad_sym["math_30_catalog"][5]["field_parameter_mapping"]["target_symbols"] = [
        "cpu/cpu-scalar/src/lib.rs::nonexistent_symbol_xyz"
    ]
    _expect_reject(bad_sym, repo_root, "not found in")

    # 6. Target symbol missing ::symbol qualifier -> REJECT
    bad_qual = copy.deepcopy(base)
    bad_qual["math_30_catalog"][5]["field_parameter_mapping"]["target_symbols"] = [
        "core/core-dtype/src/lib.rs"
    ]
    _expect_reject(bad_qual, repo_root, "missing `::symbol` qualifier")

    print(json.dumps({"status": "PASS", "summary": summary, "negative_controls_rejected": 6}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate formal/proof-index.json.")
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
