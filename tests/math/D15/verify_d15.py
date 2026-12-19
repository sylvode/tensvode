#!/usr/bin/env python3
"""Independent oracle and negative controls for D15 (AdamW atomic commit & 1e20 rollback)."""

import json
import math
import pathlib
import struct
import sys


def to_f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def adamw_step_atomic(params, states, step_t, lr, b1=0.9, b2=0.95, eps=1e-8, wd=0.0):
    next_t = step_t + 1
    bc1 = 1.0 - (b1 ** next_t)
    bc2 = 1.0 - (b2 ** next_t)
    staged = []
    for pid, w, g in params:
        if len(w) != len(g):
            raise ValueError("len mismatch")
        m_prev, v_prev = states.get(pid, ([0.0] * len(w), [0.0] * len(w)))
        if len(m_prev) != len(w) or len(v_prev) != len(w):
            raise ValueError("moment len mismatch")
        nw, nm, nv = [], [], []
        for wi, gi, mi, vi in zip(w, g, m_prev, v_prev):
            if not (math.isfinite(wi) and math.isfinite(gi)):
                raise ValueError("non-finite input")
            mn = b1 * mi + (1.0 - b1) * gi
            vn = b2 * vi + (1.0 - b2) * gi * gi
            mf, vf = to_f32(mn), to_f32(vn)
            if not (math.isfinite(mf) and math.isfinite(vf) and vf >= 0.0):
                raise ValueError("fp32 moment overflow")
            mh, vh = mn / bc1, vn / bc2
            wf = to_f32(wi * (1.0 - lr * wd) - lr * mh / (math.sqrt(vh) + eps))
            if not math.isfinite(wf):
                raise ValueError("fp32 weight overflow")
            nw.append(wf)
            nm.append(mf)
            nv.append(vf)
        staged.append((pid, nw, nm, nv))
    # Atomic publish
    new_params = []
    new_states = dict(states)
    for pid, nw, nm, nv in staged:
        new_params.append((pid, nw))
        new_states[pid] = (nm, nv)
    return new_params, new_states, next_t


def main():
    data = json.loads(pathlib.Path(__file__).with_name("D15-cases.json").read_text(encoding="utf-8"))
    c1 = data["cases"][0]
    out_p, states, step = adamw_step_atomic(
        [(1, c1["w"], c1["g"])], {}, 0, c1["lr"], c1["beta1"], c1["beta2"], c1["eps"], 0.0
    )
    assert step == 1
    for got, exp in zip(out_p[0][1], c1["expected_w"]):
        assert abs(got - exp) < 1e-6, f"closed-form mismatch {got} vs {exp}"

    # Case 2: Last param g=1e20 overflows f32 second moment -> atomic abort leaves p0 & step intact
    c2 = data["cases"][1]
    before_states = dict(states)
    try:
        adamw_step_atomic(
            [(10, list(c2["p0_w"]), list(c2["p0_g"])), (11, list(c2["p1_w"]), list(c2["p1_g"]))],
            before_states,
            step,
            0.1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("1e20 last-param gradient must abort atomically")
    assert states == before_states

    # Case 3: Multi-step exact equivalence between continuous run and checkpoint resume
    p_cont = [(1, [0.5, -0.75], [0.2, -0.3])]
    s_cont, t_cont = {}, 0
    for _ in range(3):
        res, s_cont, t_cont = adamw_step_atomic(p_cont, s_cont, t_cont, 0.05)
        p_cont = [(1, res[0][1], [0.2, -0.3])]

    p_res = [(1, [0.5, -0.75], [0.2, -0.3])]
    s_res, t_res = {}, 0
    res1, s_res, t_res = adamw_step_atomic(p_res, s_res, t_res, 0.05)
    # Simulate resume from snapshot
    s_snap = {k: (list(v[0]), list(v[1])) for k, v in s_res.items()}
    p_res = [(1, list(res1[0][1]), [0.2, -0.3])]
    for _ in range(2):
        res, s_snap, t_res = adamw_step_atomic(p_res, s_snap, t_res, 0.05)
        p_res = [(1, res[0][1], [0.2, -0.3])]
    assert p_cont == p_res and s_cont == s_snap and t_cont == t_res

    print("D15 PASS: step-1 closed form, 1e20 last-param atomic rollback, checkpoint resume parity")
    return 0


if __name__ == "__main__":
    sys.exit(main())
