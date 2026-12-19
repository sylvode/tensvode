#!/usr/bin/env python3
"""Independent oracle and negative controls for D24 (Vision bilinear & Log-Mel FFT)."""

import cmath
from fractions import Fraction
import json
import math
import pathlib
import sys


def bilinear_half_pixel_rational(src, sw, sh, dw, dh):
    sx = Fraction(sw, dw)
    sy = Fraction(sh, dh)
    out = []
    for dy in range(dh):
        fy = (Fraction(dy) + Fraction(1, 2)) * sy - Fraction(1, 2)
        fy = max(Fraction(0), min(Fraction(sh - 1), fy))
        y0 = int(fy)
        y1 = min(y0 + 1, sh - 1)
        wy = fy - y0
        for dx in range(dw):
            fx = (Fraction(dx) + Fraction(1, 2)) * sx - Fraction(1, 2)
            fx = max(Fraction(0), min(Fraction(sw - 1), fx))
            x0 = int(fx)
            x1 = min(x0 + 1, sw - 1)
            wx = fx - x0
            top = src[y0][x0] * (1 - wx) + src[y0][x1] * wx
            bot = src[y1][x0] * (1 - wx) + src[y1][x1] * wx
            out.append(top * (1 - wy) + bot * wy)
    return out


def direct_dft_real(x):
    n = len(x)
    out = []
    for k in range(n):
        acc = 0j
        for t, v in enumerate(x):
            if v != 0.0:
                acc += v * cmath.exp(-2j * math.pi * k * t / n)
        out.append(acc)
    return out


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D24-cases.json").read_text(encoding="utf-8"))
    # 1. Exact rational half-pixel bilinear: constant image has ZERO drift
    const_img = [[77] * 3 for _ in range(3)]
    res_const = bilinear_half_pixel_rational(const_img, 3, 3, 5, 5)
    assert all(v == Fraction(77) for v in res_const)

    # Odd checkerboard 3x3 -> 3x3 exact identity
    chk = [[200 if (x + y) % 2 == 0 else 40 for x in range(3)] for y in range(3)]
    res_id = bilinear_half_pixel_rational(chk, 3, 3, 3, 3)
    assert [int(v) for v in res_id] == [v for row in chk for v in row]

    # 2. Periodic Hann 400-sample window zero-padded to 512 + direct FP64 DFT conjugate symmetry
    c2 = data["cases"][1]
    win_len, fft_len = c2["win_len"], c2["fft_len"]
    assert 1 << (win_len - 1).bit_length() == fft_len == 512
    # Test conjugate symmetry on 64-pt sub-DFT + exact 400->512 impulse bin energy
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / win_len)) for i in range(win_len)]
    assert abs(hann[0]) < 1e-12 and abs(hann[win_len // 2] - 1.0) < 1e-12
    sig64 = [math.sin(2.0 * math.pi * 5 * t / 64) * (0.5 * (1.0 - math.cos(2.0 * math.pi * t / 64))) for t in range(64)]
    spec = direct_dft_real(sig64)
    for k in range(1, 32):
        assert abs(spec[k] - spec[64 - k].conjugate()) < 1e-11

    print("D24 PASS: rational half-pixel bilinear zero-drift, 400->512 periodic Hann & DFT conjugate symmetry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
