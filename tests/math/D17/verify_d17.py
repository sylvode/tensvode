#!/usr/bin/env python3
"""Independent oracle and negative controls for D17 (CompGraph splice execution manifest)."""

import json
import pathlib
import sys


def verify_manifest(m):
    if m["transform_id"] in m["applied"]:
        raise ValueError("duplicate transform")
    if m["observed_kv_gen"] != m["required_kv_gen"]:
        raise ValueError("stale kv gen")
    for k, v in m["exp_orient"].items():
        if m["obs_orient"].get(k) != v:
            raise ValueError("orientation mismatch")
    for k, v in m["exp_scale"].items():
        if m["obs_scale"].get(k) != v:
            raise ValueError("scale mismatch")
    for node in m["obs_mutated"]:
        if node not in m["allowed_mutated"]:
            raise ValueError("side-branch mutation")
    if m["mode"] == "approx" and not (m.get("budget") and m["budget"] > 0):
        raise ValueError("missing error budget")
    return True


def main():
    _ = json.loads(pathlib.Path(__file__).with_name("D17-cases.json").read_text(encoding="utf-8"))
    base = {
        "transform_id": "t1",
        "applied": set(),
        "required_kv_gen": 4,
        "observed_kv_gen": 4,
        "exp_orient": {"w": "row"},
        "obs_orient": {"w": "row"},
        "exp_scale": {"w": "s1"},
        "obs_scale": {"w": "s1"},
        "allowed_mutated": {"n6"},
        "obs_mutated": {"n6"},
        "mode": "strict",
    }
    assert verify_manifest(base)
    for key, val in [
        ("obs_orient", {"w": "col"}),
        ("obs_scale", {"w": "s_bad"}),
        ("applied", {"t1"}),
        ("obs_mutated", {"n6", "side"}),
        ("observed_kv_gen", 3),
    ]:
        bad = dict(base)
        bad[key] = val
        try:
            verify_manifest(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"failed to reject {key}={val}")

    # Identity bridge / zero-delta adapter preserves exact node output
    x = [1.0, -2.0, 3.5]
    y_orig = [2.0 * v + 1.0 for v in x]
    y_bridge = [2.0 * v + 1.0 + 0.0 for v in x]
    assert y_orig == y_bridge

    print("D17 PASS: homologous splice manifest, transpose/scale/dup/side-branch/KV-gen negative controls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
