#!/usr/bin/env python3
"""Independent exact rational-tree enumeration oracle for D07 (V in 2..=4, draft_k in 1..=4)."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
import oracle_lib  # noqa: E402


def target_dist(prefix: tuple[int, ...], vocab: int) -> list[Fraction]:
    # Deterministic prefix-dependent rational target distribution over `vocab` tokens.
    h = (sum((i + 1) * (t + 2) for i, t in enumerate(prefix)) + 1) % vocab
    weights = [Fraction((i + h) % vocab + 1, 1) for i in range(vocab)]
    # Force an explicit zero-mass token on odd prefixes to test p=0 hard rejection!
    if len(prefix) % 2 == 1 and vocab >= 3:
        weights[0] = Fraction(0, 1)
    s = sum(weights)
    return [w / s for w in weights]


def draft_dist(prefix: tuple[int, ...], vocab: int, deterministic: bool) -> list[Fraction]:
    if deterministic:
        c = len(prefix) % vocab
        return [Fraction(1, 1) if i == c else Fraction(0, 1) for i in range(vocab)]
    weights = [Fraction(((i * 3 + len(prefix) + 1) % vocab) + 1, 1) for i in range(vocab)]
    s = sum(weights)
    return [w / s for w in weights]


def enumerate_ar(vocab: int, max_len: int, eos: int | None) -> dict[tuple[int, ...], Fraction]:
    dist: dict[tuple[int, ...], Fraction] = {(): Fraction(1, 1)}
    done: dict[tuple[int, ...], Fraction] = defaultdict(lambda: Fraction(0, 1))
    for _ in range(max_len):
        nxt: dict[tuple[int, ...], Fraction] = defaultdict(lambda: Fraction(0, 1))
        for pref, prob in dist.items():
            p = target_dist(pref, vocab)
            for tok, pt in enumerate(p):
                if pt == 0:
                    continue
                seq = pref + (tok,)
                if eos is not None and tok == eos:
                    done[seq] += prob * pt
                else:
                    nxt[seq] += prob * pt
        dist = nxt
    for pref, prob in dist.items():
        done[pref] += prob
    return dict(done)


def enumerate_speculative_round(
    pref: tuple[int, ...],
    vocab: int,
    draft_k: int,
    rem_budget: int,
    eos: int | None,
    deterministic_draft: bool,
) -> dict[tuple[int, ...], Fraction]:
    """Enumerates exact rational output distribution for one speculative verify/commit round."""
    # Enumerate all draft chains of length `k_eff = min(draft_k, rem_budget - 1)` when rem_budget > 1
    k_eff = min(draft_k, max(0, rem_budget - 1))
    out: dict[tuple[int, ...], Fraction] = defaultdict(lambda: Fraction(0, 1))

    if k_eff == 0:
        p = target_dist(pref, vocab)
        for tok, pt in enumerate(p):
            if pt > 0:
                out[pref + (tok,)] += pt
        return dict(out)

    def rec_draft(slot: int, chain: tuple[int, ...], chain_prob: Fraction, qs: list[list[Fraction]]) -> None:
        if slot == k_eff:
            # Verify chain slot by slot using exact coupled acceptance min(1, p/q) and residual max(p-q, 0)
            alive_prob = chain_prob
            cur = pref
            for i in range(k_eff):
                c = chain[i]
                p = target_dist(cur, vocab)
                q = qs[i]
                acc_prob = min(Fraction(1, 1), p[c] / q[c]) if q[c] > 0 else Fraction(0, 1)
                rej_prob = Fraction(1, 1) - acc_prob
                if rej_prob > 0:
                    res = [max(pi - qi, Fraction(0, 1)) for pi, qi in zip(p, q)]
                    s_res = sum(res)
                    for z, rz in enumerate(res):
                        if rz > 0:
                            out[cur + (z,)] += alive_prob * rej_prob * (rz / s_res)
                alive_prob *= acc_prob
                if alive_prob == 0:
                    return
                cur = cur + (c,)
                if eos is not None and c == eos:
                    out[cur] += alive_prob
                    return
            # All k_eff accepted -> sample bonus token from target_dist(cur)
            p_bonus = target_dist(cur, vocab)
            for z, pz in enumerate(p_bonus):
                if pz > 0:
                    out[cur + (z,)] += alive_prob * pz
            return

        cur_pref = pref + chain
        q = draft_dist(cur_pref, vocab, deterministic_draft)
        for tok, qt in enumerate(q):
            if qt > 0:
                rec_draft(slot + 1, chain + (tok,), chain_prob * qt, qs + [q])

    rec_draft(0, (), Fraction(1, 1), [])
    return dict(out)


def enumerate_speculative_full(
    vocab: int, draft_k: int, max_len: int, eos: int | None, deterministic_draft: bool
) -> dict[tuple[int, ...], Fraction]:
    active: dict[tuple[int, ...], Fraction] = {(): Fraction(1, 1)}
    done: dict[tuple[int, ...], Fraction] = defaultdict(lambda: Fraction(0, 1))
    while active:
        nxt: dict[tuple[int, ...], Fraction] = defaultdict(lambda: Fraction(0, 1))
        for pref, prob in active.items():
            rem = max_len - len(pref)
            if rem <= 0:
                done[pref] += prob
                continue
            round_out = enumerate_speculative_round(pref, vocab, draft_k, rem, eos, deterministic_draft)
            for seq, sp in round_out.items():
                if len(seq) >= max_len or (eos is not None and seq and seq[-1] == eos):
                    done[seq] += prob * sp
                else:
                    nxt[seq] += prob * sp
        active = nxt
    return dict(done)


def main() -> int:
    # 1. Exact rational string-by-string parity across V in 2..=4, draft_k in 1..=4, deterministic & stochastic q!
    checked_configs = 0
    for vocab in (2, 3, 4):
        max_len = 4 if vocab <= 3 else 3
        ar_no_eos = enumerate_ar(vocab, max_len, eos=None)
        ar_with_eos = enumerate_ar(vocab, max_len, eos=vocab - 1)
        for draft_k in (1, 2, 3, 4):
            for det in (True, False):
                sp_no_eos = enumerate_speculative_full(vocab, draft_k, max_len, None, det)
                assert sp_no_eos == ar_no_eos, f"mismatch V={vocab} K={draft_k} det={det} no-eos"
                sp_eos = enumerate_speculative_full(vocab, draft_k, max_len, vocab - 1, det)
                assert sp_eos == ar_with_eos, f"mismatch V={vocab} K={draft_k} det={det} eos"
                checked_configs += 2

    # 2. Bimodal tie: true delta_0 gives exact [1/2, 1/2, 0] while buggy q=[1/2, 1/2, 0] collapses to [1, 0, 0]
    p_bi = [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)]
    q_true = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    marg, rej = oracle_lib.exact_rational_speculative_step(p_bi, q_true)
    assert marg == p_bi and rej == Fraction(1, 2)

    print(json.dumps({"direction": "D07", "status": "PASS", "exact_rational_configs_verified": checked_configs}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
