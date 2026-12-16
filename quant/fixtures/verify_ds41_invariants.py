#!/usr/bin/env python3
"""Standalone DeepSeek-V4.1-Flash-1214 invariant self-check (spec section DS.10).

Verifies all four normative offline checks using Python 3 stdlib only:
1. 48 distinct Engram primes >= 16,000,000 summing to [384,006,168, 384,016,682],
   543,581,798,400 routed scalars, ideal 1.00/1.15 bpw byte counts, and 4 KiB / 16 KiB
   Engram page byte totals.
2. MXFP4 low-nibble-first decoding + UE8M0 direct power-of-two multiplier (plus 0xFF NaN
   rejection) + pure-ALU 4-point IH-4 Hadamard butterfly invertibility.
3. Logical origin_id [7, 91] physical reorder, replace_expert(origin_id=7), and undo
   equivalence.
4. tv.engram.pages.v1 domain-separated 0x20/0x21 small-page Merkle verification,
   deduplicated gather, and tamper rejection (exit code 62).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import struct
import sys

FP4_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

L1_MULTS = (76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391)
L14_MULTS = (67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591)


def is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def compute_engram_primes() -> list[list[int]]:
    seen: set[int] = set()
    layer_primes: list[list[int]] = []
    for _ in range(2):
        p_layer: list[int] = []
        for _ in range(3):
            cur = 16_000_000 - 1
            for _ in range(8):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                p_layer.append(cur)
        layer_primes.append(p_layer)
    return layer_primes


def decode_mxfp4_pair(byte_val: int, ue8m0: int) -> tuple[float, float]:
    if not (0 <= ue8m0 < 255):
        raise ValueError("E_QUANT_NUMERICAL_SCALE(53): UE8M0 0xFF encodes NaN")
    scale_bits = 0x0040_0000 if ue8m0 == 0 else (ue8m0 << 23)
    scale = struct.unpack("<f", struct.pack("<I", scale_bits))[0]
    return FP4_LUT[byte_val & 0x0F] * scale, FP4_LUT[(byte_val >> 4) & 0x0F] * scale


def ih4_butterfly_4(c: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    c0, c1, c2, c3 = c
    t0, t1, t2, t3 = c0 + c1, c0 - c1, c2 + c3, c2 - c3
    return (t0 + t2, t1 + t3, t0 - t2, t1 - t3)


def assemble(
    items: dict[int, tuple[bytes, bytes, bytes]],
    physical_order: list[int],
) -> tuple[bytes, dict[tuple[int, str], tuple[int, int, bytes]]]:
    assert sorted(physical_order) == sorted(items)
    buf = bytearray()
    idx: dict[tuple[int, str], tuple[int, int, bytes]] = {}
    for eid in physical_order:
        for role, part in zip(("gate", "up", "down"), items[eid]):
            idx[(eid, role)] = (len(buf), len(part), sha256(part).digest())
            buf.extend(part)
    return bytes(buf), idx


def load_expert(
    pack: tuple[bytes, dict[tuple[int, str], tuple[int, int, bytes]]],
    origin_id: int,
) -> tuple[bytes, bytes, bytes]:
    buf, idx = pack
    out: list[bytes] = []
    for role in ("gate", "up", "down"):
        off, ln, dig = idx[(origin_id, role)]
        sl = buf[off : off + ln]
        assert len(sl) == ln and sha256(sl).digest() == dig
        out.append(sl)
    return (out[0], out[1], out[2])


def page_leaf_hash(
    shard_id: int,
    layer_id: int,
    page_idx: int,
    valid_rows: int,
    page_buf: bytes,
) -> bytes:
    hdr = b"\x20" + struct.pack("<5Q", shard_id, layer_id, page_idx, valid_rows, len(page_buf))
    return sha256(hdr + page_buf).digest()


def page_internal_hash(left: bytes, right: bytes) -> bytes:
    return sha256(b"\x21" + left + right).digest()


def merkle_root_small_pages(leaves: list[bytes]) -> bytes:
    assert leaves
    level = list(leaves)
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(page_internal_hash(left, right))
        level = nxt
    return level[0]


def check_1_primes_scalars_and_pages() -> dict[str, object]:
    layer_primes = compute_engram_primes()
    assert len(layer_primes[0]) == 24 and len(layer_primes[1]) == 24
    assert len(set(layer_primes[0] + layer_primes[1])) == 48

    counts = [sum(p) for p in layer_primes]
    assert counts == [384_006_168, 384_016_682], counts

    weights = 40 * 384 * 3 * 5120 * 2304
    assert weights == 543_581_798_400, weights
    assert [weights * pct // 800 for pct in (100, 115)] == [
        67_947_724_800,
        78_139_883_520,
    ]
    assert sum(counts) * 264 == 202_758_032_400

    page_specs = [
        (4096, 15, [25_600_412, 25_601_113], 51_201_525, 209_721_446_400, 1_638_448_800),
        (16384, 62, [6_193_648, 6_193_818], 12_387_466, 202_956_242_944, 396_398_912),
    ]
    for page_sz, exp_rpp, exp_layer_pages, exp_total_pages, exp_bytes, exp_leaf_bytes in page_specs:
        rows_per_page = page_sz // 264
        assert rows_per_page == exp_rpp
        per_layer_pages = [ceil(n / rows_per_page) for n in counts]
        assert per_layer_pages == exp_layer_pages, per_layer_pages
        total_pages = sum(per_layer_pages)
        assert total_pages == exp_total_pages
        assert total_pages * page_sz == exp_bytes
        assert total_pages * 32 == exp_leaf_bytes

    # Verify frozen odd multipliers stay strictly inside positive i64 multiplication range.
    for m in L1_MULTS + L14_MULTS:
        assert m > 0 and (m & 1) == 1
        assert m * 99_091 < (1 << 63) - 1

    return {
        "layer_row_counts": counts,
        "routed_scalars": weights,
        "engram_raw_bytes": sum(counts) * 264,
        "engram_4k_bytes": 209_721_446_400,
        "engram_16k_bytes": 202_956_242_944,
    }


def check_2_mxfp4_ue8m0_and_ih4() -> None:
    assert decode_mxfp4_pair(0xD5, 128) == (6.0, -6.0)
    try:
        decode_mxfp4_pair(0xD5, 255)
        raise AssertionError("UE8M0 0xFF NaN was not rejected")
    except ValueError as exc:
        assert "53" in str(exc)

    c = (3, -1, 2, 0)
    w = ih4_butterfly_4(c)
    assert w == (4, 6, 0, 2), w
    assert (w[0] + w[1] + w[2] + w[3]) // 4 == c[0]
    inv = ih4_butterfly_4(w)
    assert tuple(v // 4 for v in inv) == c


def check_3_origin_id_swap_replace_restore() -> None:
    src = {7: (b"g7", b"u77", b"d777"), 91: (b"g91", b"u91", b"d9191")}
    base = assemble(src, [7, 91])
    swapped = assemble(src, [91, 7])
    assert base[0] != swapped[0]
    assert all(load_expert(swapped, i) == load_expert(base, i) for i in src)

    edited = assemble({**src, 7: src[91]}, [91, 7])
    assert load_expert(edited, 7) == src[91] != load_expert(base, 7)
    assert load_expert(edited, 91) == src[91]

    restored = assemble({7: load_expert(base, 7), 91: load_expert(edited, 91)}, [7, 91])
    assert restored == base


def check_4_engram_small_page_merkle() -> None:
    raw_pages = [b"ABCD", b"EFGH", b"IJ\x00\x00"]
    valid_cnt = [2, 2, 1]
    leaves = [page_leaf_hash(1, 14, p, valid_cnt[p], raw_pages[p]) for p in range(3)]
    root = merkle_root_small_pages(leaves)
    assert len(root) == 32

    def verified_gather(disk_pages: list[bytes], req_rows: list[int]) -> tuple[bytes, int]:
        cache: dict[int, bytes] = {}
        for r in req_rows:
            p, slot = divmod(r, 2)
            assert 0 <= p < 3 and slot < valid_cnt[p]
            if p not in cache:
                buf = disk_pages[p]
                # Enforce zero tail padding on partial pages.
                valid_byte_end = valid_cnt[p] * 2
                if any(b != 0 for b in buf[valid_byte_end:]):
                    raise ValueError("E_QUANT_MERKLE_VERIFY(62): non-zero tail pad")
                if page_leaf_hash(1, 14, p, valid_cnt[p], buf) != leaves[p]:
                    raise ValueError("E_QUANT_MERKLE_VERIFY(62): leaf hash mismatch")
                cache[p] = buf
        gathered = b"".join(cache[r // 2][(r % 2) * 2 : (r % 2) * 2 + 2] for r in req_rows)
        return gathered, len(cache)

    assert verified_gather(raw_pages, [3, 0, 3, 4]) == (b"GHABGHIJ", 3)

    # Corrupt data byte -> exit 62.
    try:
        verified_gather([b"ABXD", raw_pages[1], raw_pages[2]], [1])
        raise AssertionError("corrupt page was not blocked")
    except ValueError as exc:
        assert "62" in str(exc)

    # Non-zero tail padding byte -> exit 62.
    try:
        verified_gather([raw_pages[0], raw_pages[1], b"IJ\x00\x01"], [4])
        raise AssertionError("non-zero tail padding was not blocked")
    except ValueError as exc:
        assert "62" in str(exc)

    # Cross-layer hash domain separation check (layer 1 vs layer 14 must differ).
    assert page_leaf_hash(1, 1, 0, 2, raw_pages[0]) != leaves[0]


def cross_check_repo_fixtures(repo_root: Path) -> None:
    """Optionally cross-check JSON fixture files under quant/fixtures and cases/ds41."""
    primes_path = repo_root / "cases" / "ds41" / "engram_primes_mults.json"
    if primes_path.is_file():
        data = json.loads(primes_path.read_text(encoding="utf-8"))
        layer_primes = compute_engram_primes()
        assert data["layers"]["1"]["primes"] == layer_primes[0]
        assert data["layers"]["14"]["primes"] == layer_primes[1]
        assert [int(x) for x in data["layers"]["1"]["multipliers_dec"]] == list(L1_MULTS)
        assert [int(x) for x in data["layers"]["14"]["multipliers_dec"]] == list(L14_MULTS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run DS.10 DeepSeek-V4.1-Flash-1214 offline invariant self-checks."
    )
    parser.add_argument(
        "--check-fixtures",
        action="store_true",
        help="Also cross-check cases/ds41/engram_primes_mults.json when present.",
    )
    args = parser.parse_args(argv)

    summary = check_1_primes_scalars_and_pages()
    check_2_mxfp4_ue8m0_and_ih4()
    check_3_origin_id_swap_replace_restore()
    check_4_engram_small_page_merkle()
    if args.check_fixtures:
        repo_root = Path(__file__).resolve().parents[2]
        cross_check_repo_fixtures(repo_root)

    print(
        "DS v3.2 self-check OK "
        f"(routed_scalars={summary['routed_scalars']:,}, "
        f"engram_rows={summary['layer_row_counts']}, "
        f"4k={summary['engram_4k_bytes']:,} B, "
        f"16k={summary['engram_16k_bytes']:,} B)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
