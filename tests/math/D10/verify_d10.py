#!/usr/bin/env python3
"""Independent oracle and negative controls for D10 (RoPE geometry, norm preservation, overflow)."""

import json
import math
import pathlib
import sys


def inv_freqs_standard(rotary_dim, base_theta):
    half = rotary_dim // 2
    return [1.0 / (base_theta ** (2.0 * i / rotary_dim)) for i in range(half)]


def apply_rope_2d(vec, pos, inv_freqs, interleaved=False, mscale=1.0):
    rotary_dim = 2 * len(inv_freqs)
    half = len(inv_freqs)
    out = list(vec)
    for i, freq in enumerate(inv_freqs):
        angle = float(pos) * freq
        c = math.cos(angle) * mscale
        s = math.sin(angle) * mscale
        if interleaved:
            i0, i1 = 2 * i, 2 * i + 1
        else:
            i0, i1 = i, i + half
        x0, x1 = vec[i0], vec[i1]
        out[i0] = x0 * c - x1 * s
        out[i1] = x0 * s + x1 * c
    return out


def l2_norm(v):
    return math.sqrt(sum(x * x for x in v))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    cases_path = pathlib.Path(__file__).with_name("D10-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    c1 = data["cases"][0]
    head_dim = c1["head_dim"]
    rotary_dim = c1["rotary_dim"]
    inv_freqs = inv_freqs_standard(rotary_dim, c1["base_theta"])

    q = [(i - 7.5) * 0.13 for i in range(head_dim)]
    k = [((i * 5) % 13 - 6.0) * 0.17 for i in range(head_dim)]

    for interleaved in (False, True):
        # 1. Unit amplitude preserves norm across pos=0, page boundary, and 1M context max pos
        q_norm = l2_norm(q)
        for pos in c1["positions"]:
            q_rot = apply_rope_2d(q, pos, inv_freqs, interleaved=interleaved, mscale=1.0)
            assert abs(l2_norm(q_rot) - q_norm) < 1e-12
            # Unrotated tail channels bit-identical
            assert q_rot[rotary_dim:] == q[rotary_dim:]

        # 2. Relative position invariance: <R(p+d) q, R(p) k> == <R(d) q, R(0) k>
        delta = 37
        d_ref = dot(
            apply_rope_2d(q, delta, inv_freqs, interleaved=interleaved),
            apply_rope_2d(k, 0, inv_freqs, interleaved=interleaved),
        )
        for base_p in (1, 16, 4096, 1000000):
            d_shifted = dot(
                apply_rope_2d(q, base_p + delta, inv_freqs, interleaved=interleaved),
                apply_rope_2d(k, base_p, inv_freqs, interleaved=interleaved),
            )
            assert abs(d_shifted - d_ref) < 1e-10, f"rel dot drift {abs(d_shifted - d_ref)}"

        # 3. Scaled YaRN path scales rotated slice norm by exact mscale, leaving tail untouched
        mscale = 0.1 * math.log(8.0) + 1.0
        q_scaled = apply_rope_2d(q, 128, inv_freqs, interleaved=interleaved, mscale=mscale)
        rot_norm_before = l2_norm(q[:rotary_dim])
        rot_norm_after = l2_norm(q_scaled[:rotary_dim])
        assert abs(rot_norm_after - mscale * rot_norm_before) < 1e-12
        assert q_scaled[rotary_dim:] == q[rotary_dim:]

    # 4. Ragged position u32 overflow check
    c2 = data["cases"][1]
    assert c2["base_pos"] + (c2["seq_len"] - 1) > (2**32 - 1), "must trigger u32 overflow"

    print("D10 PASS: half-split & interleaved RoPE norm, relative-pos invariance, mscale norm, 1M pos, u32 overflow")
    return 0


if __name__ == "__main__":
    sys.exit(main())
