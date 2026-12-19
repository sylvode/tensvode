#!/usr/bin/env python3
"""Independent D02 oracle: exact rational/exponent-mantissa FP4/FP8/UE8M0 roundtrip & RNE midpoints."""
from __future__ import annotations

import json
import math
import struct
from fractions import Fraction
from pathlib import Path


def decode_fp4_exact(nibble: int) -> Fraction:
    sign = -1 if (nibble & 0x8) else 1
    exp = (nibble >> 1) & 0x3
    mant = nibble & 0x1
    if exp == 0:
        return Fraction(sign * mant, 2)
    return Fraction(sign * (2 + mant), 2) * (Fraction(2) ** (exp - 1))


def decode_e4m3fn_exact(b: int) -> Fraction | None:
    sign = -1 if (b & 0x80) else 1
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0x0F and mant == 0x07:
        return None
    if exp == 0:
        return Fraction(sign * mant, 8) * (Fraction(1, 2) ** 6)
    return Fraction(sign * (8 + mant), 8) * (Fraction(2) ** (exp - 7))


def decode_e5m2_exact(b: int) -> tuple[str, Fraction | None]:
    sign = -1 if (b & 0x80) else 1
    exp = (b >> 2) & 0x1F
    mant = b & 0x03
    if exp == 0x1F:
        return ("nan", None) if mant != 0 else ("inf", Fraction(sign))
    if exp == 0:
        return ("fin", Fraction(sign * mant, 4) * (Fraction(1, 2) ** 14))
    return ("fin", Fraction(sign * (4 + mant), 4) * (Fraction(2) ** (exp - 15)))


def rne_encode_from_table(val: Fraction, pos_table: list[tuple[int, Fraction]], neg: bool, sat_code: int, nonsat_code: int | None, saturate: bool) -> int:
    sign_bit = 0x80 if (len(pos_table) > 8) else 0x08
    a = abs(val)
    max_code, max_val = pos_table[-1]
    if a > max_val:
        if saturate:
            return (sign_bit if neg else 0) | sat_code
        assert nonsat_code is not None
        return (sign_bit if neg else 0) | nonsat_code
    best_code = 0
    best_dist: Fraction | None = None
    for code, tv in pos_table:
        d = abs(a - tv)
        if best_dist is None or d < best_dist or (d == best_dist and (code & 1) == 0):
            best_dist = d
            best_code = code
    return (sign_bit if neg else 0) | best_code


def main() -> int:
    cases = json.loads((Path(__file__).parent / "D02-cases.json").read_text(encoding="utf-8"))

    # 1. Exhaustive FP4 E2M1 (16 codes) + midpoints + FP32 neighbors.
    fp4_pos = [(c, decode_fp4_exact(c)) for c in range(8)]
    for c in range(16):
        v = decode_fp4_exact(c)
        neg = bool(c & 0x8)
        rt = rne_encode_from_table(v, fp4_pos, neg, 7, None, True)
        assert rt == c, f"FP4 roundtrip failed for {c}: got {rt}"
    for m in cases["fp4_midpoints"]:
        fv = Fraction.from_float(float(m["input"]))
        got = rne_encode_from_table(fv, fp4_pos, False, 7, None, True)
        assert got == m["expect_nibble"], f"FP4 midpoint {m}: got {got}"
        # Adjacent FP32 nextafter strictly below and above midpoint resolve strictly to lower/upper neighbor!
        lo = math.nextafter(float(m["input"]), -math.inf)
        hi = math.nextafter(float(m["input"]), math.inf)
        c_lo = rne_encode_from_table(Fraction.from_float(lo), fp4_pos, False, 7, None, True)
        c_hi = rne_encode_from_table(Fraction.from_float(hi), fp4_pos, False, 7, None, True)
        assert c_lo < c_hi, f"FP4 neighbor separation failed around {m['input']}: {c_lo} vs {c_hi}"

    # 2. Exhaustive FP8 E4M3FN (256 codes, 254 finite + 2 NaN) roundtrip + saturation vs NaN.
    e4m3_pos = [(c, decode_e4m3fn_exact(c)) for c in range(127)]
    e4m3_pos_typed = [(c, v) for c, v in e4m3_pos if v is not None]
    assert len(e4m3_pos_typed) == 127
    for c in range(256):
        v = decode_e4m3fn_exact(c)
        if v is None:
            continue
        neg = bool(c & 0x80)
        rt = rne_encode_from_table(v, e4m3_pos_typed, neg, 0x7E, 0x7F, True)
        assert rt == c, f"E4M3FN roundtrip mismatch on {c}: got {rt}"
    # Verify exact midpoint rounding between adjacent positive finite E4M3FN values.
    for i in range(len(e4m3_pos_typed) - 1):
        c0, v0 = e4m3_pos_typed[i]
        c1, v1 = e4m3_pos_typed[i + 1]
        mid = (v0 + v1) / 2
        got = rne_encode_from_table(mid, e4m3_pos_typed, False, 0x7E, 0x7F, True)
        expected = c0 if (c0 & 1) == 0 else c1
        assert got == expected, f"E4M3FN midpoint {c0}/{c1} failed: got {got} expected {expected}"
    for ov in cases["e4m3fn_overflow"]:
        fv = Fraction.from_float(float(ov["input"]))
        got = rne_encode_from_table(fv, e4m3_pos_typed, ov["input"] < 0, 0x7E, 0x7F, ov["saturate"])
        assert got == ov["expect_byte"], f"E4M3FN overflow mismatch {ov}: got {got}"

    # 3. Exhaustive FP8 E5M2 (256 codes) roundtrip on all 248 finite values.
    e5m2_pos = [(c, v) for c in range(124) for kind, v in [decode_e5m2_exact(c)] if kind == "fin" and v is not None]
    assert len(e5m2_pos) == 124
    for c in range(256):
        kind, v = decode_e5m2_exact(c)
        if kind != "fin" or v is None:
            continue
        neg = bool(c & 0x80)
        rt = rne_encode_from_table(v, e5m2_pos, neg, 0x7B, 0x7C, False)
        assert rt == c, f"E5M2 roundtrip mismatch on {c}: got {rt}"

    # 4. Exhaustive UE8M0 (255 finite powers of two + 0xFF NaN).
    for u in range(255):
        bits = 0x0040_0000 if u == 0 else (u << 23)
        fval = struct.unpack("<f", struct.pack("<I", bits))[0]
        assert math.isfinite(fval) and fval > 0.0
    for ub in cases["ue8m0_bounds"]:
        x = float(ub["input"])
        if ub.get("expect_none"):
            assert x <= 0.0
        else:
            exp_ceil = math.ceil(math.log2(x)) + 127
            assert exp_ceil == ub["expect_byte"]

    print(
        json.dumps(
            {
                "direction": "D02",
                "status": "PASS",
                "fp4_codes": 16,
                "fp8_e4m3fn_codes": 256,
                "fp8_e5m2_codes": 256,
                "ue8m0_codes": 256,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
