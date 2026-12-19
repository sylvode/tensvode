#!/usr/bin/env python3
"""Independent oracle and negative controls for D13 (KV page generation tokens & COW)."""

import json
import pathlib
import sys


class RefKvArena:
    def __init__(self, total_pages, cap):
        self.cap = cap
        self.free_ids = list(reversed(range(total_pages)))
        self.gens = {}
        self.pages = {}

    def alloc(self, domain):
        if not self.free_ids:
            raise RuntimeError("exhausted")
        pid = self.free_ids.pop()
        gen = self.gens.get(pid, 0) + 1
        self.gens[pid] = gen
        self.pages[pid] = {
            "gen": gen,
            "domain": domain,
            "shareable": domain == "public",
            "valid": 0,
            "data": [0.0] * self.cap,
            "leases": 1,
        }
        return (pid, gen)

    def _get(self, handle):
        pid, gen = handle
        if pid not in self.pages or self.pages[pid]["gen"] != gen:
            raise ValueError("stale handle")
        return self.pages[pid]

    def release(self, handle):
        p = self._get(handle)
        if p["leases"] == 0:
            raise ValueError("underflow")
        p["leases"] -= 1

    def free_zeroize(self, handle):
        p = self._get(handle)
        if p["leases"] != 0:
            raise ValueError("active lease")
        pid, _ = handle
        p["data"] = [0.0] * self.cap
        del self.pages[pid]
        self.gens[pid] += 1
        self.free_ids.append(pid)

    def cow_fork(self, handle, copy_tokens, dst_domain):
        if dst_domain == "public":
            raise ValueError("public dst forbidden")
        src = self._get(handle)
        if copy_tokens > src["valid"] or copy_tokens > self.cap:
            raise ValueError("oob copy")
        dst_h = self.alloc(dst_domain)
        dst = self._get(dst_h)
        dst["data"][:copy_tokens] = src["data"][:copy_tokens]
        dst["valid"] = copy_tokens
        dst["shareable"] = False
        return dst_h

    def publish_check(self, handle, expected_domain, device_done, ckpt_ready):
        p = self._get(handle)
        if p["domain"] != expected_domain or not p["shareable"] or not device_done or not ckpt_ready:
            raise ValueError("publish gate failed")


def main():
    cases_path = pathlib.Path(__file__).with_name("D13-cases.json")
    data = json.loads(cases_path.read_text(encoding="utf-8"))

    # Case 1: ABA reuse stale handle, active lease block, double free, zeroized reuse
    arena = RefKvArena(2, 4)
    h1 = arena.alloc("public")
    arena._get(h1)["data"] = [1.0, 2.0, 3.0, 4.0]
    arena._get(h1)["valid"] = 3

    for bad_op in (
        lambda: arena.free_zeroize(h1),  # active lease
    ):
        try:
            bad_op()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")

    arena.release(h1)
    arena.free_zeroize(h1)

    # Double free fails
    try:
        arena.free_zeroize(h1)
    except ValueError:
        pass
    else:
        raise AssertionError("double free must fail")

    # Reallocate same physical pid into private tenant
    h2 = arena.alloc("tenant-7")
    assert h2[0] == h1[0] and h2[1] > h1[1]
    assert arena._get(h2)["data"] == [0.0, 0.0, 0.0, 0.0]

    # Stale handle h1 rejected
    try:
        arena._get(h1)
    except ValueError:
        pass
    else:
        raise AssertionError("stale handle must fail")

    # Case 2: CoW fork + publish gate negative controls
    arena2 = RefKvArena(3, 4)
    hp = arena2.alloc("public")
    arena2._get(hp)["data"] = [10.0, 20.0, 30.0, 0.0]
    arena2._get(hp)["valid"] = 3
    hcow = arena2.cow_fork(hp, 2, "tenant-9")
    assert arena2._get(hcow)["data"] == [10.0, 20.0, 0.0, 0.0]
    for args in (
        (hp, "public", False, True),
        (hp, "public", True, False),
        (hcow, "tenant-9", True, True),  # non-shareable private tail
    ):
        try:
            arena2.publish_check(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"publish gate should reject {args}")
    arena2.publish_check(hp, "public", True, True)

    # Case 3: Restore prefix length <= prompt_len - 1
    c3 = data["cases"][2]
    restored = min(c3["matched_len"], c3["prompt_len"] - 1)
    assert restored == c3["expected_restored"] == 4

    print("D13 PASS: generation ABA reject, active-lease guard, double-free reject, zeroize, COW & publish gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
