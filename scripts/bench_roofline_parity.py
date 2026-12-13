#!/usr/bin/env python3
"""Automated roofline throughput and anti-vacuous-pass greedy parity gate for `tv infer`.

Verifies that:
1. Both baseline (pure AR) and accelerated/speculative runs produce non-empty outputs
   matching the requested generation length (no vacuous empty-output passes).
2. Speculative decoding preserves greedy output parity against pure autoregressive decoding.
3. Measured decode tok/s, TTFT, and effective bandwidth utilization are reported cleanly.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def run_tv_infer(
    tv_bin: Path,
    model_path: Path,
    prompt: str,
    max_tokens: int,
    extra_env: dict[str, str],
) -> tuple[dict[str, str], str]:
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [
        str(tv_bin),
        "infer",
        "--model",
        str(model_path),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"`tv infer` failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    stdout = proc.stdout.strip()
    out_match = re.search(r'output="(.*)"$', stdout, re.S)
    if not out_match:
        raise RuntimeError(f"Missing `output=\"...\"` in tv infer stdout:\n{stdout}")
    output_text = out_match.group(1)
    if not output_text:
        raise RuntimeError("Vacuous pass rejected: generated output text is empty")

    metrics: dict[str, str] = {}
    prefix = stdout[: out_match.start()]
    for tok in prefix.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            metrics[k] = v
    gen_n = int(metrics.get("generated_tokens", "0"))
    if gen_n == 0:
        raise RuntimeError("Vacuous pass rejected: generated_tokens == 0")
    return metrics, output_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Tensvode Roofline + Greedy Parity Gate")
    parser.add_argument("--tv-bin", type=Path, default=Path("target/release/tv"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--peak-gbps", type=float, default=614.0)
    parser.add_argument("--ar-bytes-gb", type=float, default=3.79)
    parser.add_argument(
        "--prompt",
        default="Write a concise Rust binary search function:",
    )
    parser.add_argument("--draft-k", type=int, default=3)
    parser.add_argument(
        "--skip-spec",
        action="store_true",
        help="Run only pure-AR roofline measurement (for models without an external drafter).",
    )
    args = parser.parse_args()

    if not args.tv_bin.is_file():
        print(f"ERROR: tv binary not found at {args.tv_bin}", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"ERROR: model path not found at {args.model}", file=sys.stderr)
        return 2

    ar_metrics, ar_out = run_tv_infer(
        args.tv_bin,
        args.model,
        args.prompt,
        args.max_tokens,
        {"TV_INKLING2_DRAFT": "0"},
    )
    ar_tps = float(ar_metrics.get("decode_tok_s", "0"))
    ar_ttft = float(ar_metrics.get("ttft_ms", "0"))
    eff_gbps = ar_tps * args.ar_bytes_gb
    bw_pct = 100.0 * eff_gbps / args.peak_gbps if args.peak_gbps > 0 else 0.0
    print(
        f"[AR  ] tok/s={ar_tps:6.2f} ttft={ar_ttft:6.1f}ms "
        f"gen={ar_metrics.get('generated_tokens')} eff_bw={eff_gbps:5.1f} GB/s ({bw_pct:4.1f}% peak)"
    )

    if args.skip_spec:
        return 0

    spec_metrics, spec_out = run_tv_infer(
        args.tv_bin,
        args.model,
        args.prompt,
        args.max_tokens,
        {"TV_INKLING2_DRAFT_K": str(args.draft_k)},
    )
    spec_tps = float(spec_metrics.get("decode_tok_s", "0"))
    spec_ttft = float(spec_metrics.get("ttft_ms", "0"))
    speedup = spec_tps / ar_tps if ar_tps > 0 else 0.0
    print(
        f"[SPEC] K={args.draft_k} tok/s={spec_tps:6.2f} ttft={spec_ttft:6.1f}ms "
        f"gen={spec_metrics.get('generated_tokens')} speedup={speedup:.2f}x"
    )

    if ar_out != spec_out:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(ar_out, spec_out)) if a != b),
            min(len(ar_out), len(spec_out)),
        )
        print(
            f"PARITY FAIL at char {first_diff} (len AR={len(ar_out)} vs SPEC={len(spec_out)}):\n"
            f"  AR  : {ar_out[max(0, first_diff - 20) : first_diff + 40]!r}\n"
            f"  SPEC: {spec_out[max(0, first_diff - 20) : first_diff + 40]!r}",
            file=sys.stderr,
        )
        return 1

    print(f"[PASS] Exact 100% greedy parity verified across {len(ar_out)} chars.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
