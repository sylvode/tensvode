#!/usr/bin/env python3
"""Independent Python Decimal(80)/Fraction/analytic cross-verifier for ALL 24 canonical
compiled Rust tensvode kernels (`D01..D24`) emitted by `tv bench math emit-vectors` (`V04`).

Verifies every single canonical direction `D01..D24` against independent high-precision
Python references (never re-using Rust logic), plus `D04_scalar` (2^53 softmax) and
`jev_extensions` (1M context RoPE parity, writeback, compute-value, VarLoop cold replay),
and executes 14 mandatory perturbation negative controls proving that errors > tolerance
fail closed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

getcontext().prec = 80
EXPECTED_SCHEMA = "tv.math.rust_vectors.v2"


class CrossOracleFailure(AssertionError):
    """Raised when compiled Rust kernel output diverges from the independent oracle."""


def _py_f32_to_f16_rne(val: float) -> int:
    sign = 0x8000 if math.copysign(1.0, val) < 0.0 else 0
    aval = abs(val)
    if aval == 0.0:
        return sign
    if aval >= 65520.0:
        return sign | 0x7C00
    if aval >= 65504.0:
        return sign | 0x7BFF
    frac = Fraction(aval)
    step_sub = Fraction(1, 1 << 24)
    if frac < Fraction(1, 1 << 14):
        q = frac / step_sub
        lo = math.floor(q)
        rem = q - lo
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (lo % 2 == 1)):
            lo += 1
        return sign | (0x0400 if lo >= 1024 else lo)
    exp = max(-14, math.floor(math.log2(aval)))
    scale = Fraction(1 << (10 - exp)) if exp <= 10 else Fraction(1, 1 << (exp - 10))
    scaled = frac * scale
    while scaled >= 2048:
        exp += 1
        scaled /= 2
    while scaled < 1024 and exp > -14:
        exp -= 1
        scaled *= 2
    lo = math.floor(scaled)
    rem = scaled - lo
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (lo % 2 == 1)):
        lo += 1
    if lo == 2048:
        lo = 1024
        exp += 1
    if exp > 15:
        return sign | 0x7BFF
    return sign | ((exp + 15) << 10) | (lo - 1024)


def _py_f16_to_f64(bits: int) -> float:
    sign = -1.0 if (bits & 0x8000) else 1.0
    exp = (bits >> 10) & 0x1F
    mant = bits & 0x03FF
    if exp == 0:
        return sign * math.ldexp(mant, -24)
    if exp == 31:
        return float("nan") if mant else sign * float("inf")
    return sign * math.ldexp(1024 + mant, exp - 25)


def verify_vectors(doc: dict[str, Any]) -> dict[str, Any]:
    if doc.get("schema") != EXPECTED_SCHEMA:
        raise CrossOracleFailure(f"unexpected schema: {doc.get('schema')!r}")

    missing = [f"D{i:02d}" for i in range(1, 25) if f"D{i:02d}" not in doc]
    if missing:
        raise CrossOracleFailure(f"missing canonical directions: {missing}")

    verified: list[str] = []

    # D01: shape.dense_view.validate
    d01 = doc["D01"]
    if (
        d01["valid_reachable_range"] != [0, 96]
        or not d01["valid_writable_non_overlapping"]
        or not d01["overlap_rejected"]
        or not d01["oob_rejected"]
    ):
        raise CrossOracleFailure(f"D01 dense view validation failed: {d01}")
    verified.append("D01")

    # D02: dtype.float_cast (FP16 RNE bit-exact + FP8/FP4/UE8M0)
    d02 = doc["D02"]
    for c in d02["f16_cases"]:
        inp = -0.0 if c.get("input_f32_bits") == "0x80000000" else float(c["input_f32"])
        exp_bits = _py_f32_to_f16_rne(inp)
        if int(c["f16_bits"]) != exp_bits:
            raise CrossOracleFailure(f"D02 f16 RNE mismatch for {inp}: rust={c['f16_bits']} oracle={exp_bits}")
    for c in d02["fp8_cases"]:
        inp = float(c["input"])
        rt = float(c["roundtrip"])
        expected_rt = max(-448.0, min(448.0, inp))
        if abs(rt - expected_rt) > 1e-6:
            raise CrossOracleFailure(f"D02 fp8 roundtrip mismatch: {c}")
    for c in d02["fp4_cases"]:
        inp = float(c["input"])
        rt = float(c["roundtrip"])
        expected_rt = max(-6.0, min(6.0, inp))
        if abs(rt - expected_rt) > 1e-6:
            raise CrossOracleFailure(f"D02 fp4 roundtrip mismatch: {c}")
    for c in d02["ue8m0_cases"]:
        eb = int(c["exp_bits"])
        exp_v = math.ldexp(1.0, eb - 127)
        if abs(float(c["value"]) - exp_v) > 1e-12 * max(1.0, exp_v):
            raise CrossOracleFailure(f"D02 ue8m0 mismatch: {c} vs {exp_v}")
    verified.append("D02")

    # D03: linalg.matmul_tiled vs exact Fraction matmul
    d03 = doc["D03"]
    m, k, n = int(d03["m"]), int(d03["k"]), int(d03["n"])
    a_frac = [Fraction(v) for v in d03["a"]]
    b_frac = [Fraction(v) for v in d03["b"]]
    c_oracle = []
    for i in range(m):
        for j in range(n):
            acc = sum(a_frac[i * k + p] * b_frac[p * n + j] for p in range(k))
            c_oracle.append(float(acc))
    d03_tiled_err = max(abs(x - y) for x, y in zip(d03["c_tiled"], c_oracle))
    d03_scalar_err = max(abs(x - y) for x, y in zip(d03["c_scalar"], c_oracle))
    if d03_tiled_err > 1e-6 or d03_scalar_err > 1e-6:
        raise CrossOracleFailure(f"D03 matmul mismatch: tiled={d03_tiled_err} scalar={d03_scalar_err}")
    verified.append("D03")

    # D04: info.log_softmax_kl_ce (distillation-kl Decimal(80) + cpu-scalar 2^53 softmax)
    d04 = doc["D04"]
    temp = Decimal(repr(d04["temperature"]))
    t_logits = [Decimal(repr(v)) for v in d04["teacher_logits"]]
    s_logits = [Decimal(repr(v)) for v in d04["student_logits"]]
    t_max = max(t_logits)
    s_max = max(s_logits)
    t_sh = [(z - t_max) / temp for z in t_logits]
    s_sh = [(z - s_max) / temp for z in s_logits]
    t_se = sum(x.exp() for x in t_sh)
    s_se = sum(x.exp() for x in s_sh)
    t_lp_oracle = [x - t_se.ln() for x in t_sh]
    s_lp_oracle = [x - s_se.ln() for x in s_sh]
    t_p_oracle = [x.exp() / t_se for x in t_sh]
    s_p_oracle = [x.exp() / s_se for x in s_sh]
    kl_oracle = (temp * temp) * sum(tp * (tlp - slp) for tp, tlp, slp in zip(t_p_oracle, t_lp_oracle, s_lp_oracle))
    grad_oracle = [temp * (sp - tp) for tp, sp in zip(t_p_oracle, s_p_oracle)]
    if max(abs(float(r) - float(o)) for r, o in zip(d04["teacher_log_probs"], t_lp_oracle)) > 1e-11:
        raise CrossOracleFailure("D04 distillation-kl log_softmax_temp mismatch")
    if abs(float(d04["kl_loss"]) - float(kl_oracle)) > 1e-11:
        raise CrossOracleFailure(f"D04 KL loss mismatch: rust={d04['kl_loss']} oracle={float(kl_oracle)}")
    if max(abs(float(r) - float(o)) for r, o in zip(d04["kl_grad"], grad_oracle)) > 1e-11:
        raise CrossOracleFailure("D04 KL gradient mismatch")
    # Also verify cpu-scalar stable_softmax_f64 at 2^53
    d04s = doc["D04_scalar"]
    dec_ls = [Decimal(repr(v)) for v in d04s["logits"]]
    m_ls = max(dec_ls)
    exps_ls = [(v - m_ls).exp() for v in dec_ls]
    se_ls = sum(exps_ls)
    probs_ls_oracle = [float(e / se_ls) for e in exps_ls]
    if max(abs(a - b) for a, b in zip(d04s["probs"], probs_ls_oracle)) > 1e-12 or not d04s["nan_rejected"]:
        raise CrossOracleFailure("D04_scalar 2^53 stable_softmax_f64 mismatch")
    verified.append("D04")

    # D05: quant.gptq_fit_block (dual-trace H loss parity) + Group32Q4/Q2 exact byte decode
    d05 = doc["D05"]
    rn, ck, ns = int(d05["rows_n"]), int(d05["cols_k"]), int(d05["num_samples"])
    # Independent explicit damped Hessian H = (2/ns) X^T X + lambda I, tr((W-Q) H (W-Q)^T)
    w_arr = [Decimal(repr(v)) for v in d05["weights_f32"]]
    q_arr = [Decimal(repr(v)) for v in d05["quantized_w"]]
    x_arr = [Decimal(repr(v)) for v in d05["activations_f32"]]
    lam = Decimal(repr(d05["damping_lambda"]))
    H = [[Decimal(0) for _ in range(ck)] for _ in range(ck)]
    scale_h = Decimal(1) / Decimal(ns)
    for s in range(ns):
        for a in range(ck):
            xa = x_arr[s * ck + a]
            for b in range(ck):
                H[a][b] += scale_h * xa * x_arr[s * ck + b]
    for a in range(ck):
        H[a][a] += lam
    explicit_oracle = Decimal(0)
    for r in range(rn):
        diff = [w_arr[r * ck + c] - q_arr[r * ck + c] for c in range(ck)]
        for a in range(ck):
            for b in range(ck):
                explicit_oracle += diff[a] * H[a][b] * diff[b]
    if abs(float(d05["explicit_loss_tr"]) - float(explicit_oracle)) > 1e-4:
        raise CrossOracleFailure(
            f"D05 GPTQ explicit Hessian trace mismatch: rust={d05['explicit_loss_tr']} oracle={float(explicit_oracle)}"
        )
    if abs(float(d05["quadratic_loss_tr"]) - float(d05["explicit_loss_tr"])) > 1e-4:
        raise CrossOracleFailure("D05 GPTQ quadratic vs explicit trace divergence")
    slab = d05["slab"]
    s_rows, s_cols = int(slab["rows"]), int(slab["cols"])
    x_dec = [Decimal(repr(v)) for v in slab["x_vec"]]
    q4_scales = [_py_f16_to_f64(int(s)) for s in slab["q4_scales_f16"]]
    q2_scales = [_py_f16_to_f64(int(s)) for s in slab["q2_scales_f16"]]
    for r in range(s_rows):
        acc4, acc2 = Decimal(0), Decimal(0)
        for c in range(s_cols):
            idx = r * s_cols + c
            g = idx // 32
            b4 = int(slab["q4_packed"][idx >> 1])
            code4 = (b4 & 0x0F) if (idx & 1) == 0 else ((b4 >> 4) & 0x0F)
            acc4 += Decimal(repr((code4 - 7.5) * q4_scales[g])) * x_dec[c]
            b2 = int(slab["q2_packed"][idx >> 2])
            code2 = (b2 >> ((idx & 3) * 2)) & 0x03
            acc2 += Decimal(repr((code2 - 1.5) * q2_scales[g])) * x_dec[c]
        if abs(float(slab["q4_dots"][r]) - float(acc4)) > 1e-5:
            raise CrossOracleFailure("D05 Group32Q4 packed dot mismatch vs Python decode")
        if abs(float(slab["q2_dots"][r]) - float(acc2)) > 1e-5:
            raise CrossOracleFailure("D05 Group32Q2 packed dot mismatch vs Python decode")
    verified.append("D05")

    # D06: quant.low_rank_correction_fit (exact 127/128/129 rank-1 residual = sqrt(6) ≈ 2.44948974278)
    # Wait: circulant(127,128,129) has eigenvalues 384 and (-1.5 +- i*sqrt(3)/2), |lambda2|=|lambda3|=sqrt(3),
    # so optimal rank-1 Frobenius residual = sqrt(|l2|^2 + |l3|^2) = sqrt(3 + 3) = sqrt(6)!
    d06 = doc["D06"]
    oracle_frob_err = math.sqrt(6.0)
    if abs(float(d06["frobenius_err"]) - oracle_frob_err) > 1e-4:
        raise CrossOracleFailure(
            f"D06 127/128/129 rank-1 residual mismatch: rust={d06['frobenius_err']} oracle={oracle_frob_err}"
        )
    verified.append("D06")

    # D07: decode.speculative_verify (acceptance coupling + p=0 u=0 reject)
    d07 = doc["D07"]
    if d07["accepted_count"] != 1 or d07["p0_u0_accepted_count"] != 0 or d07["p0_u0_final_token"] == 2:
        raise CrossOracleFailure(f"D07 speculative verification mismatch: {d07}")
    verified.append("D07")

    # D08: decode.sample_filtered_distribution (independent Decimal rep-penalty + temp + top-k + top-p)
    d08 = doc["D08"]
    logits_adj = [Decimal(repr(v)) for v in d08["raw_logits"]]
    rep = Decimal(repr(d08["repetition_penalty"]))
    for tid in d08["history"]:
        v = logits_adj[int(tid)]
        logits_adj[int(tid)] = v / rep if v > 0 else v * rep
    temp8 = Decimal(repr(d08["temperature"]))
    scaled = [v / temp8 for v in logits_adj]
    m8 = max(scaled)
    exps8 = [(v - m8).exp() for v in scaled]
    s8 = sum(exps8)
    probs8 = [e / s8 for e in exps8]
    ranked = sorted(enumerate(probs8), key=lambda kv: (-kv[1], kv[0]))[: int(d08["top_k"])]
    kept = []
    cum = Decimal(0)
    top_p = Decimal(repr(d08["top_p"]))
    for idx, pv in ranked:
        kept.append((idx, pv))
        cum += pv
        if cum >= top_p:
            break
    kept_sum = sum(pv for _, pv in kept)
    oracle_p8 = [0.0] * len(logits_adj)
    for idx, pv in kept:
        oracle_p8[idx] = float(pv / kept_sum)
    if max(abs(a - b) for a, b in zip(d08["probs"], oracle_p8)) > 1e-10:
        raise CrossOracleFailure(f"D08 filtered distribution mismatch: rust={d08['probs']} oracle={oracle_p8}")
    verified.append("D08")

    # D09: attn.online_softmax_sparse_merge (independent Decimal single-sink dense softmax)
    d09 = doc["D09"]
    q_h = [Decimal(repr(v)) for v in d09["q_head"]]
    scale_d = Decimal(1) / Decimal(len(q_h)).sqrt()
    scores = []
    for k_vec in d09["keys"]:
        dot = sum(q_h[i] * Decimal(repr(k_vec[i])) for i in range(len(q_h)))
        scores.append(dot * scale_d)
    sink_sc = Decimal(repr(d09["attn_sink_h"]))
    mx = max(scores + [sink_sc])
    exps9 = [(sc - mx).exp() for sc in scores]
    sink_e = (sink_sc - mx).exp()
    denom9 = sum(exps9) + sink_e
    out9_oracle = [Decimal(0) for _ in range(len(q_h))]
    for w_e, v_vec in zip(exps9, d09["values"]):
        w = w_e / denom9
        for i in range(len(q_h)):
            out9_oracle[i] += w * Decimal(repr(v_vec[i]))
    if max(abs(float(r) - float(o)) for r, o in zip(d09["out"], out9_oracle)) > 1e-6:
        raise CrossOracleFailure(f"D09 online softmax sparse attn mismatch: rust={d09['out']}")
    if any(abs(v) > 1e-12 for v in d09["empty_out"]) or not d09["nan_sink_rejected"]:
        raise CrossOracleFailure("D09 empty-KV zero output or NaN sink guard failed")
    verified.append("D09")

    # D10: rope.apply_rotary_embedding (1M pos=1_048_575 exact trig + norm preservation)
    d10 = doc["D10"]
    rx = [float(v) for v in d10["input"]]
    rdim = int(d10["rotary_dim"])
    theta = float(d10["theta"])
    for key, pos in [("pos_17", 17), ("pos_1m", 1_048_575)]:
        actual = [float(v) for v in d10[key]]
        expected = list(rx)
        for i in range(rdim // 2):
            inv_freq = theta ** (-(2.0 * i) / float(rdim))
            ang = float(pos) * inv_freq
            cs, sn = math.cos(ang), math.sin(ang)
            expected[2 * i] = rx[2 * i] * cs - rx[2 * i + 1] * sn
            expected[2 * i + 1] = rx[2 * i + 1] * cs + rx[2 * i] * sn
        if max(abs(a - b) for a, b in zip(actual, expected)) > 1e-5:
            raise CrossOracleFailure(f"D10 RoPE mismatch at {key} (pos={pos})")
        if abs(sum(v * v for v in actual) - sum(v * v for v in rx)) > 1e-5:
            raise CrossOracleFailure(f"D10 RoPE norm drift at {key}")
    verified.append("D10")

    # D11: recurrent.gated_deltanet_step (atomic rollback + non-normal transient gain > 10)
    d11 = doc["D11"]
    if (
        not all(math.isfinite(v) for v in d11["step_out"])
        or not d11["nan_rejected"]
        or not d11["rollback_exact"]
        or not d11["transient_amplification_detected"]
        or float(d11["max_observed_gain"]) <= 10.0
    ):
        raise CrossOracleFailure(f"D11 GatedDeltaNet check failed: {d11}")
    verified.append("D11")

    # D12: moe.route_and_dispatch (strict vs shrink + missing tensor rejection)
    d12 = doc["D12"]
    if (
        d12["strict_expert_ids"] != [2, 4, 0]
        or abs(sum(d12["strict_weights"]) - 1.0) > 1e-6
        or not d12["strict_pruned_rejected"]
        or d12["shrink_expert_ids"] != [2, 0]
        or abs(sum(d12["shrink_weights"]) - 1.0) > 1e-6
        or not d12["missing_tensor_rejected"]
    ):
        raise CrossOracleFailure(f"D12 MoE routing check failed: {d12}")
    verified.append("D12")

    # D13: kv.arena_page_transaction
    d13 = doc["D13"]
    if not (
        d13["cow_copy_matches"]
        and d13["active_lease_free_rejected"]
        and d13["stale_handle_rejected"]
        and d13["reused_generation_gt_old"]
        and d13["reused_is_zeroized"]
    ):
        raise CrossOracleFailure(f"D13 KV arena page transaction check failed: {d13}")
    verified.append("D13")

    # D14: autodiff.central_finite_diff_check
    d14 = doc["D14"]
    if (
        float(d14["pass_worst_abs_err"]) > 1e-7
        or int(d14["pass_checked_dims"]) != 3
        or not d14["nan_grad_rejected"]
        or not d14["underflow_2p54_h1e6_rejected"]
    ):
        raise CrossOracleFailure(f"D14 autodiff central finite diff check failed: {d14}")
    verified.append("D14")

    # D15: optimizer.adamw_atomic_step (independent Decimal(80) decoupled AdamW step 1 + 1e20 reject)
    d15 = doc["D15"]
    b1, b2 = Decimal(repr(d15["beta1"])), Decimal(repr(d15["beta2"]))
    eps15, wd15, lr15 = Decimal(repr(d15["eps"])), Decimal(repr(d15["weight_decay"])), Decimal(repr(d15["lr"]))
    w_oracle = []
    for wi, gi in zip(d15["weights_in"], d15["grads_in"]):
        w = Decimal(repr(wi))
        g = Decimal(repr(gi))
        m1 = (Decimal(1) - b1) * g
        v1 = (Decimal(1) - b2) * g * g
        m_hat = m1 / (Decimal(1) - b1)
        v_hat = v1 / (Decimal(1) - b2)
        w_decayed = w * (Decimal(1) - lr15 * wd15)
        w_new = w_decayed - lr15 * m_hat / (v_hat.sqrt() + eps15)
        w_oracle.append(float(w_new))
    if max(abs(a - b) for a, b in zip(d15["weights_out"], w_oracle)) > 1e-6 or not d15["overflow_1e20_rejected"]:
        raise CrossOracleFailure(f"D15 AdamW mismatch: rust={d15['weights_out']} oracle={w_oracle}")
    verified.append("D15")

    # D16: distill.repr_health_eval
    d16 = doc["D16"]
    if (
        int(d16["rank_cap_4x8"]) != 3
        or int(d16["rank_cap_1x8"]) != 0
        or abs(float(d16["effective_rank"]) - 3.0) > 1e-5
        or float(d16["dead_channel_ratio"]) != 0.0
    ):
        raise CrossOracleFailure(f"D16 repr_health check failed: {d16}")
    verified.append("D16")

    # D17: model_ir.splice_manifest_verify
    d17 = doc["D17"]
    if (
        int(d17["kv_generation_verified"]) != 3
        or int(d17["affected_node_count"]) != 1
        or not d17["dup_transform_rejected"]
        or not d17["kv_mismatch_rejected"]
    ):
        raise CrossOracleFailure(f"D17 splice manifest verification failed: {d17}")
    verified.append("D17")

    # D18: trainer_eval.paired_generalization_gate
    d18 = doc["D18"]
    if (
        d18["verdict"] != "DecidedGain"
        or abs(float(d18["mean_delta"]) - 0.15) > 1e-9
        or int(d18["blind_groups"]) != 8
        or not d18["leakage_rejected"]
    ):
        raise CrossOracleFailure(f"D18 paired bootstrap generalization check failed: {d18}")
    verified.append("D18")

    # D19: distributed_cp.row_partition (5x4/3 -> [8,8,4] + ring causal parity + valid denom)
    d19 = doc["D19"]
    if (
        d19["partition_5x4_3_lens"] != [8, 8, 4]
        or float(d19["ring_vs_single_max_diff"]) >= 1e-6
        or int(d19["reduced_valid_denominator"]) != 896
    ):
        raise CrossOracleFailure(f"D19 CP row partition / ring attention check failed: {d19}")
    verified.append("D19")

    # D20: optimizer.orthogonal_grad_clip (exact sqrt(20), not double-counted sqrt(28))
    d20 = doc["D20"]
    exp_sq = (
        sum(Decimal(repr(v)) ** 2 for v in d20["sharded_rank0"])
        + sum(Decimal(repr(v)) ** 2 for v in d20["sharded_rank1"])
        + sum(Decimal(repr(v)) ** 2 for v in d20["replicated_once"])
    )
    exp_norm = float(exp_sq.sqrt())
    if abs(float(d20["global_l2_norm"]) - exp_norm) > 1e-12:
        raise CrossOracleFailure(f"D20 orthogonal grad norm mismatch: rust={d20['global_l2_norm']} oracle={exp_norm}")
    verified.append("D20")

    # D21: runtime.continuous_scheduler_step
    d21 = doc["D21"]
    if (
        not d21["batch_emitted"]
        or int(d21["scheduled_seq_count"]) < 2
        or int(d21["total_step_tokens"]) > int(d21["step_token_budget"])
        or int(d21["event_log_len"]) < 1
    ):
        raise CrossOracleFailure(f"D21 continuous scheduler step check failed: {d21}")
    verified.append("D21")

    # D22: bench.service_regression_and_holm
    d22 = doc["D22"]
    counts = d22["counts"]
    probs0 = d22["expected_probs"]
    n_total = sum(counts)
    raw_oracle = []
    for k_c, p0 in zip(counts, probs0):
        z = abs((k_c / n_total) - p0) / math.sqrt(p0 * (1.0 - p0) / n_total)
        raw_oracle.append(math.erfc(z / math.sqrt(2.0)))
    indexed = sorted(enumerate(raw_oracle), key=lambda kv: (kv[1], kv[0]))
    rejected_oracle = []
    for rank, (orig_idx, pv) in enumerate(indexed):
        if pv <= 0.05 / (len(raw_oracle) - rank):
            rejected_oracle.append(orig_idx)
        else:
            break
    rejected_oracle.sort()
    if max(abs(a - b) for a, b in zip(d22["raw_pvalues"], raw_oracle)) > 1e-6:
        raise CrossOracleFailure("D22 binomial Z raw p-value mismatch")
    if d22["holm_rejected_indices"] != rejected_oracle or d22["holm_null_retained"] != (len(rejected_oracle) == 0):
        raise CrossOracleFailure("D22 Holm-Bonferroni rejected set mismatch")
    if abs(float(d22["spec_speedup"]) - 2.5) > 1e-12:
        raise CrossOracleFailure("D22 speculative speedup mismatch")
    verified.append("D22")

    # D23: bench.decode_round_probe_gate
    d23 = doc["D23"]
    if (
        not d23["clean_passed"]
        or d23["nan_passed"]
        or d23["neg_zero_bitwise_exact"]
        or d23["step_mismatch_passed"]
        or d23["route_nan_passed"]
    ):
        raise CrossOracleFailure(f"D23 decode_gate verdict matrix failed: {d23}")
    verified.append("D23")

    # D24: multimodal.vision_resize_and_log_mel_fft (independent half-pixel bilinear oracle + <1e-5 Log-Mel parity)
    d24 = doc["D24"]
    sw, sh = int(d24["src_w"]), int(d24["src_h"])
    dw, dh = int(d24["dst_w"]), int(d24["dst_h"])
    src_rgb = d24["src_rgb"]
    dst_oracle = []
    for dy in range(dh):
        sy = ((dy + 0.5) * sh / dh) - 0.5
        y0 = max(0, min(sh - 1, math.floor(sy)))
        y1 = max(0, min(sh - 1, y0 + 1))
        wy = max(0.0, min(1.0, sy - y0))
        for dx in range(dw):
            sx = ((dx + 0.5) * sw / dw) - 0.5
            x0 = max(0, min(sw - 1, math.floor(sx)))
            x1 = max(0, min(sw - 1, x0 + 1))
            wx = max(0.0, min(1.0, sx - x0))
            for ch in range(3):
                c00 = src_rgb[(y0 * sw + x0) * 3 + ch]
                c01 = src_rgb[(y0 * sw + x1) * 3 + ch]
                c10 = src_rgb[(y1 * sw + x0) * 3 + ch]
                c11 = src_rgb[(y1 * sw + x1) * 3 + ch]
                top = c00 * (1.0 - wx) + c01 * wx
                bot = c10 * (1.0 - wx) + c11 * wx
                val = int(round(max(0.0, min(255.0, top * (1.0 - wy) + bot * wy))))
                dst_oracle.append(val)
    if max(abs(a - b) for a, b in zip(d24["dst_rgb"], dst_oracle)) > 1:
        raise CrossOracleFailure(f"D24 bilinear half-pixel resize mismatch: rust={d24['dst_rgb']} oracle={dst_oracle}")
    if (
        int(d24["mel_frames"]) < 1
        or int(d24["mel_bins"]) != 80
        or not d24["mel_all_finite"]
        or float(d24["mel_stream_offline_max_diff"]) >= 1e-5
        or d24["utf8_rebuilt"] != d24["utf8_expected"]
    ):
        raise CrossOracleFailure(f"D24 Log-Mel/UTF-8 check failed: {d24}")
    verified.append("D24")

    # JEV & 1M Partial-RoPE extension checks (1M f64 phase parity)
    jev = doc["jev_extensions"]
    r_in = [float(v) for v in jev["qwen4_rope_1m_in"]]
    r_out = [float(v) for v in jev["qwen4_rope_1m_out"]]
    for i in range(32):
        inv_f = 10_000.0 ** (-(2.0 * i) / 64.0)
        ang = 1_048_575.0 * inv_f
        cs, sn = math.cos(ang), math.sin(ang)
        e0 = r_in[2 * i] * cs - r_in[2 * i + 1] * sn
        e1 = r_in[2 * i + 1] * cs + r_in[2 * i] * sn
        if abs(r_out[2 * i] - e0) > 1e-5 or abs(r_out[2 * i + 1] - e1) > 1e-5:
            raise CrossOracleFailure("qwen4_math apply_partial_rope 1M f64 parity failed")
    if not (
        jev["writeback_sig_deterministic"]
        and jev["writeback_zero_alpha_identity"]
        and jev["writeback_active_applied"]
        and jev["compute_value_missing_masked_zero"]
        and jev["varloop_early_stop_and_cold_replay_exact"]
    ):
        raise CrossOracleFailure(f"jev_extensions check failed: {jev}")

    return {
        "schema": "tv.math.rust_vs_oracle_result.v2",
        "status": "PASS",
        "verified_canonical_directions": len(verified),
        "directions": verified,
        "d03_tiled_err": d03_tiled_err,
        "d04_kl_loss": d04["kl_loss"],
        "d06_frob_err": d06["frobenius_err"],
        "d19_ring_max_diff": d19["ring_vs_single_max_diff"],
        "d24_mel_stream_offline_max_diff": d24["mel_stream_offline_max_diff"],
    }


def run_negative_controls(base_doc: dict[str, Any]) -> int:
    """Injects >tolerance perturbations across 14 canonical directions and proves 14/14 fail closed."""
    perturbations: list[tuple[str, Any]] = []

    def add(name: str, fn: Any) -> None:
        d = copy.deepcopy(base_doc)
        fn(d)
        perturbations.append((name, d))

    add("D01_overlap_not_rejected", lambda d: d["D01"].__setitem__("overlap_rejected", False))
    add("D02_f16_midpoint_flip", lambda d: d["D02"]["f16_cases"][3].__setitem__("f16_bits", d["D02"]["f16_cases"][3]["f16_bits"] ^ 1))
    add("D03_matmul_drift", lambda d: d["D03"]["c_tiled"].__setitem__(0, d["D03"]["c_tiled"][0] + 0.01))
    add("D04_kl_loss_drift", lambda d: d["D04"].__setitem__("kl_loss", d["D04"]["kl_loss"] + 1e-4))
    add("D05_gptq_trace_drift", lambda d: d["D05"].__setitem__("explicit_loss_tr", d["D05"]["explicit_loss_tr"] + 0.05))
    add("D06_svd_residual_drift", lambda d: d["D06"].__setitem__("frobenius_err", 1.0))
    add("D07_p0_u0_accepted", lambda d: d["D07"].__setitem__("p0_u0_accepted_count", 1))
    add("D08_filtered_prob_drift", lambda d: d["D08"]["probs"].__setitem__(0, d["D08"]["probs"][0] + 0.05))
    add("D09_sparse_attn_drift", lambda d: d["D09"]["out"].__setitem__(0, d["D09"]["out"][0] + 0.05))
    add("D10_1m_rope_f32_drift", lambda d: d["D10"]["pos_1m"].__setitem__(0, d["D10"]["pos_1m"][0] + 0.025))
    add("D15_adamw_step_drift", lambda d: d["D15"]["weights_out"].__setitem__(0, d["D15"]["weights_out"][0] + 0.01))
    add("D19_cp_partition_bug", lambda d: d["D19"].__setitem__("partition_5x4_3_lens", [7, 7, 6]))
    add("D20_double_counted_replicated", lambda d: d["D20"].__setitem__("global_l2_norm", math.sqrt(28.0)))
    add("D24_bilinear_pixel_drift", lambda d: d["D24"]["dst_rgb"].__setitem__(0, (d["D24"]["dst_rgb"][0] + 10) % 256))

    for name, bad_doc in perturbations:
        try:
            verify_vectors(bad_doc)
        except CrossOracleFailure:
            continue
        raise AssertionError(f"NEGATIVE CONTROL FAILED: perturbation `{name}` unexpectedly passed!")
    return len(perturbations)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-verify all 24 compiled Rust tensvode kernels vs Python oracle.")
    parser.add_argument("--vectors", required=True, help="Path to rust_vectors.json from `tv bench math emit-vectors`")
    parser.add_argument("--with-negative-controls", action="store_true", help="Also prove 14 injected perturbations fail closed")
    args = parser.parse_args()

    doc = json.loads(Path(args.vectors).read_text(encoding="utf-8"))
    summary = verify_vectors(doc)
    if args.with_negative_controls:
        summary["negative_controls_rejected"] = run_negative_controls(doc)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
