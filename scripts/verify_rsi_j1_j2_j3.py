#!/usr/bin/env python3
"""End-to-end J1/J2/J3 verification script for Tensvode RSI closed-loop contracts.

Verifies:
  - J1: Strict real-model identity lock, invalid-path fail-fast, demo backend
        consistency, and (when --ink2-model is given) real-model receipt +
        deterministic answer + tool call/result roundtrip.
  - J2: PRX-trajectory-v1 ingestion with SHA-256 dataset manifest verification.
  - J3: Frozen-base real LoRA training (including Transformer attention
        `gqa_blocks.last.o_proj`), separate-process export & verification
        (A->A pass, A->B fail), tampered-adapter & cross-base rejection,
        live `tv serve` Base -> Candidate -> exact Rollback proof, and
        independent held-out generation evaluation.

Usage example:
  python3 scripts/verify_rsi_j1_j2_j3.py \
    --tv target/release/tv \
    --tv-train target/release/tv-train \
    --ink2-model /path/to/Inkling-2-Mini-UD-Q4_K_M \
    --hf-model /path/to/SmolLM2-135M-Instruct \
    --wrong-base-model /path/to/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def run_cmd(
    cmd: list[str],
    *,
    expect_ok: bool = True,
    timeout: int = 300,
    allowed_fail_codes: tuple[int, ...] = (1, 2, 3, 4),
    expect_err_substr: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if expect_ok and proc.returncode != 0:
        fail(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    if not expect_ok:
        if proc.returncode == 0:
            fail(
                f"Command unexpectedly succeeded: {' '.join(cmd)}\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )
        if proc.returncode not in allowed_fail_codes:
            fail(
                f"Negative test exited with unrelated code {proc.returncode} "
                f"(allowed={allowed_fail_codes}): {' '.join(cmd)}\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )
        if expect_err_substr is not None:
            combined = proc.stdout + "\n" + proc.stderr
            if expect_err_substr not in combined:
                fail(
                    f"Negative test missing expected error `{expect_err_substr}`: {' '.join(cmd)}\n"
                    f"--- combined ---\n{combined}"
                )
    return proc


def parse_kv_line(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in text.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def sha256_dir_weights(model_dir: Path) -> str:
    h = hashlib.sha256()
    files = sorted(
        p
        for p in model_dir.iterdir()
        if p.is_file() and p.name.endswith((".safetensors", ".gguf"))
    )
    if not files:
        fail(f"No .safetensors or .gguf shards found in {model_dir}")
    for path in files:
        h.update(path.name.encode("utf-8"))
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


class ManagedServer:
    def __init__(self, cmd: list[str], port: int, ready_timeout: int, log_path: Path):
        self.cmd = cmd
        self.port = port
        self.ready_timeout = ready_timeout
        self.log_path = log_path
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_file: Any = None

    def __enter__(self) -> ManagedServer:
        self.log_file = self.log_path.open("wb")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.ready_timeout
        health_url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(errors="replace")[-2000:]
                fail(
                    f"Server exited early (rc={self.proc.returncode}): "
                    f"{' '.join(self.cmd)}\n--- log ---\n{tail}"
                )
            try:
                body = http_json(health_url, timeout=2.0)
                if body.get("status") == "ok":
                    return self
            except Exception:
                time.sleep(0.5)
        self._terminate()
        tail = self.log_path.read_text(errors="replace")[-2000:]
        fail(
            f"Server did not become ready within {self.ready_timeout}s on port {self.port}\n"
            f"--- log ---\n{tail}"
        )
        return self

    def _close_log(self) -> None:
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

    def _terminate(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._close_log()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._terminate()


def verify_j1_demo_and_guards(
    tv: str, port: int, ready_timeout: int, work_dir: Path, report: dict[str, Any]
) -> None:
    run_cmd([tv, "serve", "--require-real-model", "--port", str(port)], expect_ok=False)
    ok("J1.a: --require-real-model without --model rejected")

    run_cmd(
        [tv, "serve", "--model", str(work_dir / "missing-model-dir"), "--port", str(port)],
        expect_ok=False,
    )
    ok("J1.b: invalid --model path rejected")

    with ManagedServer(
        [tv, "serve", "--port", str(port)],
        port=port,
        ready_timeout=ready_timeout,
        log_path=work_dir / "demo_serve.log",
    ):
        health = http_json(f"http://127.0.0.1:{port}/health")
        receipt_ep = http_json(f"http://127.0.0.1:{port}/v1/tensvode/receipt")
        models = http_json(f"http://127.0.0.1:{port}/v1/models")

        if not (health.get("is_demo") is True and health.get("is_demo_model") is True):
            fail(f"J1.c demo /health missing is_demo/is_demo_model=true: {health}")
        top_backend = health.get("backend")
        nested_backend = health.get("receipt", {}).get("backend")
        ep_backend = receipt_ep.get("backend")
        if not (top_backend == nested_backend == ep_backend == "tier0-cpu"):
            fail(
                f"J1.c backend label mismatch: top={top_backend!r}, "
                f"nested={nested_backend!r}, receipt_ep={ep_backend!r}"
            )
        if not models.get("data"):
            fail(f"J1.c /v1/models returned empty data: {models}")
        report["j1_demo"] = {
            "backend": top_backend,
            "receipt_backend": nested_backend,
            "is_demo_model": health["is_demo_model"],
            "base_sha256": health.get("base_sha256"),
        }
        ok(
            f"J1.c: demo /health & /v1/tensvode/receipt unified backend={top_backend} "
            f"is_demo_model=true"
        )


def verify_j1_real_ink2(
    tv: str,
    model_dir: Path,
    port: int,
    ready_timeout: int,
    work_dir: Path,
    report: dict[str, Any],
) -> None:
    run_id = "rsi-j1-verify"
    with ManagedServer(
        [
            tv,
            "serve",
            "--model",
            str(model_dir),
            "--require-real-model",
            "--run-id",
            run_id,
            "--port",
            str(port),
        ],
        port=port,
        ready_timeout=ready_timeout,
        log_path=work_dir / "ink2_serve.log",
    ):
        health = http_json(f"http://127.0.0.1:{port}/health")
        if health.get("is_demo") is not False or health.get("is_demo_model") is not False:
            fail(f"J1.d real model reported demo mode: {health}")
        if health.get("backend") != health.get("receipt", {}).get("backend"):
            fail(f"J1.d top/nested backend mismatch: {health}")
        base_sha = health.get("base_sha256", "")
        if len(base_sha) != 64:
            fail(f"J1.d expected 64-char base_sha256, got {base_sha!r}")
        if health.get("run_id") != run_id:
            fail(f"J1.d run_id mismatch: {health.get('run_id')!r}")

        chat = http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": health["model_id"],
                "temperature": 0.0,
                "max_tokens": 32,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is 17 * 23? Reply with just the number.",
                    }
                ],
            },
            timeout=120.0,
        )
        ans = (chat["choices"][0]["message"].get("content") or "").strip()
        if "391" not in ans:
            fail(f"J1.d real model failed math sanity check (expected 391, got {ans!r})")

        tool_def = [
            {
                "type": "function",
                "function": {
                    "name": "get_port_status",
                    "description": "Return port status for a host.",
                    "parameters": {
                        "type": "object",
                        "properties": {"port": {"type": "integer"}},
                        "required": ["port"],
                    },
                },
            }
        ]
        turn1 = http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": health["model_id"],
                "temperature": 0.0,
                "max_tokens": 128,
                "tools": tool_def,
                "messages": [
                    {
                        "role": "user",
                        "content": "Call get_port_status for port 18080 now.",
                    }
                ],
            },
            timeout=120.0,
        )
        t1_msg = turn1["choices"][0]["message"]
        tcalls = t1_msg.get("tool_calls") or []
        if not tcalls:
            fail(f"J1.d real model did not emit tool_calls: {turn1}")
        tc = tcalls[0]
        turn2 = http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": health["model_id"],
                "temperature": 0.0,
                "max_tokens": 96,
                "tools": tool_def,
                "messages": [
                    {
                        "role": "user",
                        "content": "Call get_port_status for port 18080 now.",
                    },
                    t1_msg,
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": '{"port": 18080, "state": "LISTENING"}',
                    },
                ],
            },
            timeout=120.0,
        )
        t2_text = (turn2["choices"][0]["message"].get("content") or "").strip()
        if "18080" not in t2_text and "LISTENING" not in t2_text.upper():
            fail(f"J1.d tool roundtrip final answer unexpected: {t2_text!r}")

        report["j1_real_ink2"] = {
            "model_id": health["model_id"],
            "backend": health["backend"],
            "base_sha256": base_sha,
            "shards": len(health.get("receipt", {}).get("shards") or []),
            "math_answer": ans,
            "tool_name": tc["function"]["name"],
            "tool_roundtrip_answer": t2_text,
        }
        ok(
            f"J1.d: real model {health['model_id']} backend={health['backend']} "
            f"sha={base_sha[:12]}.. math=391 tool_roundtrip=ok"
        )


def write_rsi_datasets(work_dir: Path) -> tuple[Path, Path, Path]:
    train_path = work_dir / "prx_trajectories.jsonl"
    manifest_path = work_dir / "prx_manifest.json"
    eval_path = work_dir / "heldout_eval.jsonl"

    pairs = [
        ("rsi-tr-001", "grp-j1", "Codeword for J1 identity lock?", "LOCK-SHA256-OK"),
        ("rsi-tr-002", "grp-j2", "Codeword for J2 trajectory ingest?", "INGEST-MASK-OK"),
        ("rsi-tr-003", "grp-j3", "Codeword for J3 adapter rollback?", "ROLLBACK-EXACT-OK"),
        ("rsi-tr-004", "grp-attn", "Codeword for attention LoRA target?", "OPROJ-LORA-OK"),
    ]
    sys_msg = "Respond with the exact Tensvode RSI token."

    lines = []
    for sid, gid, q, a in pairs:
        row = {
            "schema_version": "prx-trajectory-v1",
            "sample_id": sid,
            "task_family": "rsi-contract",
            "group_id": gid,
            "split": "train",
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        }
        lines.append(json.dumps(row))
    raw_train = "\n".join(lines) + "\n"
    train_path.write_text(raw_train, encoding="utf-8")

    dataset_sha = hashlib.sha256(raw_train.encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": "prx-trajectory-v1",
        "split": "train",
        "dataset_sha256": dataset_sha,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # R01: Strictly disjoint held-out validation set (0/4 overlap with training pairs/groups).
    heldout_pairs = [
        ("rsi-val-001", "grp-val-mem", "Codeword for memory arena isolation?", "ARENA-ISOLATED-OK"),
        ("rsi-val-002", "grp-val-ce", "Codeword for stable logsumexp loss?", "LOGSUMEXP-EXACT-OK"),
        ("rsi-val-003", "grp-val-kl", "Codeword for reverse KL reference?", "REVKL-FROZEN-OK"),
        ("rsi-val-004", "grp-val-r12", "Codeword for reward evidence gate?", "REWARD-TRUTH-OK"),
    ]
    eval_lines = []
    for _, _, q, a in heldout_pairs:
        prompt = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        eval_lines.append(json.dumps({"prompt": prompt, "expected": a}))
    eval_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    return train_path, manifest_path, eval_path


def query_deterministic_completion(port: int, model_id: str, prompt: str) -> str:
    resp = http_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 24,
            "messages": [
                {"role": "system", "content": "Respond with the exact Tensvode RSI token."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60.0,
    )
    return (resp["choices"][0]["message"].get("content") or "").strip()


def verify_j2_and_j3(
    tv: str,
    tv_train: str,
    hf_model: Path,
    wrong_base: Path | None,
    backend: str,
    target_layer: str,
    rank: int,
    steps: int,
    lr: float,
    port: int,
    ready_timeout: int,
    work_dir: Path,
    report: dict[str, Any],
) -> None:
    train_path, manifest_path, eval_path = write_rsi_datasets(work_dir)

    ingest_proc = run_cmd(
        [
            tv_train,
            "ingest",
            "--dataset",
            str(train_path),
            "--manifest",
            str(manifest_path),
            "--training-only",
        ]
    )
    ingest_kv = parse_kv_line(ingest_proc.stdout)
    if ingest_kv.get("accepted") != "4" or ingest_kv.get("rejected") != "0":
        fail(f"J2 ingest counts unexpected: {ingest_proc.stdout}")
    report["j2_ingest"] = ingest_kv
    ok(
        f"J2: ingested 4/4 prx-trajectory-v1 rows with manifest digest "
        f"dataset_sha256={ingest_kv.get('dataset_sha256', '')[:12]}.."
    )

    base_weights_before = sha256_dir_weights(hf_model)
    lora_dir_a = work_dir / "lora_cand_a"
    lora_proc = run_cmd(
        [
            tv_train,
            "lora",
            "--model",
            str(hf_model),
            "--dataset",
            str(train_path),
            "--manifest",
            str(manifest_path),
            "--out",
            str(lora_dir_a),
            "--target-layer",
            target_layer,
            "--backend",
            backend,
            "--strict",
            "--rank",
            str(rank),
            "--steps",
            str(steps),
            "--lr",
            str(lr),
            "--artifact-id",
            "cand-a",
        ]
    )
    lora_kv = parse_kv_line(lora_proc.stdout)
    if lora_kv.get("actual_backend") != backend:
        fail(
            f"J3.a: expected actual_backend={backend}, got {lora_kv.get('actual_backend')!r} "
            f"(stdout={lora_proc.stdout})"
        )
    base_weights_after = sha256_dir_weights(hf_model)
    if base_weights_before != base_weights_after:
        fail("J3.a: base model weights mutated during LoRA training!")
    loss_start = float(lora_kv["loss_start"])
    loss_end = float(lora_kv["loss_end"])
    if not (loss_end < loss_start):
        fail(f"J3.a: LoRA loss did not decrease: {loss_start} -> {loss_end}")

    adapter_cfg = json.loads((lora_dir_a / "tv-adapter-manifest.json").read_text(encoding="utf-8"))
    resolved_target = adapter_cfg["target_layer"]
    adapter_sha = adapter_cfg["adapter_sha256"]
    base_sha = adapter_cfg["base_sha256"]
    if len(adapter_sha) != 64 or len(base_sha) != 64:
        fail(f"J3.a: invalid SHA-256 digests in adapter_config.json: {adapter_cfg}")
    report["j3_lora"] = {
        "artifact_id": adapter_cfg["artifact_id"],
        "target_layer": resolved_target,
        "rank": adapter_cfg["rank"],
        "steps": steps,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "base_sha256": base_sha,
        "adapter_sha256": adapter_sha,
        "base_model_unchanged": True,
    }
    ok(
        f"J3.a: real frozen-base LoRA ({resolved_target}, rank={rank}, steps={steps}) "
        f"loss {loss_start:.4f} -> {loss_end:.4f} adapter_sha={adapter_sha[:12]}.."
    )

    # Train a distinct 2-step candidate B to verify cross-candidate A->B rejection.
    lora_dir_b = work_dir / "lora_cand_b"
    run_cmd(
        [
            tv_train,
            "lora",
            "--model",
            str(hf_model),
            "--dataset",
            str(train_path),
            "--manifest",
            str(manifest_path),
            "--out",
            str(lora_dir_b),
            "--target-layer",
            target_layer,
            "--rank",
            str(rank),
            "--steps",
            "2",
            "--lr",
            str(lr),
            "--seed",
            "99",
            "--artifact-id",
            "cand-b",
        ]
    )

    # J3.b: Separate-process export & verify + negative tamper/mismatch checks.
    export_dir = work_dir / "exported_cand_a"
    run_cmd(
        [
            tv_train,
            "export",
            "--candidate",
            str(lora_dir_a),
            "--base-model",
            str(hf_model),
            "--out",
            str(export_dir),
            "--run-id",
            "rsi-verify-export",
            "--strict",
        ]
    )
    run_cmd(
        [
            tv_train,
            "verify",
            "--artifact",
            str(export_dir),
            "--base-model",
            str(hf_model),
            "--reference-candidate",
            str(lora_dir_a),
            "--strict",
        ]
    )
    run_cmd(
        [
            tv_train,
            "verify",
            "--artifact",
            str(export_dir),
            "--base-model",
            str(hf_model),
            "--reference-candidate",
            str(lora_dir_b),
            "--strict",
        ],
        expect_ok=False,
    )
    ok("J3.b: separate-process export & verify (A->A PASS, A->B REJECTED)")

    tampered_dir = work_dir / "lora_tampered"
    shutil.copytree(lora_dir_a, tampered_dir)
    weights_file = tampered_dir / "adapter_weights.bin"
    raw = bytearray(weights_file.read_bytes())
    raw[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw))
    run_cmd(
        [
            tv,
            "serve",
            "--model",
            str(hf_model),
            "--adapter",
            str(tampered_dir),
            "--require-real-model",
            "--port",
            str(port),
        ],
        expect_ok=False,
    )
    ok("J3.b: corrupted adapter rejected by `tv serve` before binding")

    if wrong_base is not None:
        run_cmd(
            [
                tv,
                "serve",
                "--model",
                str(wrong_base),
                "--adapter",
                str(lora_dir_a),
                "--require-real-model",
                "--port",
                str(port),
            ],
            expect_ok=False,
        )
        ok(f"J3.b: cross-base adapter mismatch rejected against {wrong_base.name}")

    # J3.c: Live Base -> Candidate -> Exact Rollback proof.
    probe_prompt = "Codeword for attention LoRA target?"
    with ManagedServer(
        [
            tv,
            "serve",
            "--model",
            str(hf_model),
            "--require-real-model",
            "--port",
            str(port),
        ],
        port=port,
        ready_timeout=ready_timeout,
        log_path=work_dir / "hf_base.log",
    ):
        base_health = http_json(f"http://127.0.0.1:{port}/health")
        base_adapter_id = base_health.get("adapter_id") or base_health.get("receipt", {}).get("adapter_id")
        if base_adapter_id:
            fail(f"J3.c base serve unexpectedly had adapter_id: {base_health}")
        base_out = query_deterministic_completion(port, base_health["model_id"], probe_prompt)

    with ManagedServer(
        [
            tv,
            "serve",
            "--model",
            str(hf_model),
            "--adapter",
            str(lora_dir_a),
            "--require-real-model",
            "--port",
            str(port),
        ],
        port=port,
        ready_timeout=ready_timeout,
        log_path=work_dir / "hf_cand.log",
    ):
        cand_health = http_json(f"http://127.0.0.1:{port}/health")
        if cand_health.get("adapter_sha256") != adapter_sha:
            fail(
                f"J3.c candidate adapter_sha256 mismatch: "
                f"{cand_health.get('adapter_sha256')} != {adapter_sha}"
            )
        if cand_health.get("base_sha256") != base_health.get("base_sha256"):
            fail("J3.c candidate base_sha256 drifted from base serve!")
        cand_adapter_id = cand_health.get("adapter_id") or cand_health.get("receipt", {}).get("adapter_id")
        if not cand_adapter_id:
            fail(f"J3.c candidate serve missing adapter_id: {cand_health}")
        cand_out = query_deterministic_completion(port, cand_health["model_id"], probe_prompt)

    with ManagedServer(
        [
            tv,
            "serve",
            "--model",
            str(hf_model),
            "--require-real-model",
            "--port",
            str(port),
        ],
        port=port,
        ready_timeout=ready_timeout,
        log_path=work_dir / "hf_rollback.log",
    ):
        rb_health = http_json(f"http://127.0.0.1:{port}/health")
        rb_adapter_id = rb_health.get("adapter_id") or rb_health.get("receipt", {}).get("adapter_id")
        if rb_adapter_id:
            fail(f"J3.c rollback serve unexpectedly had adapter_id: {rb_health}")
        rb_out = query_deterministic_completion(port, rb_health["model_id"], probe_prompt)

    if rb_out != base_out:
        fail(f"J3.c rollback output diverged from base: {rb_out!r} != {base_out!r}")
    report["j3_live_serve"] = {
        "base_sha256": base_health["base_sha256"],
        "candidate_adapter_id": cand_adapter_id,
        "candidate_adapter_sha256": cand_health.get("adapter_sha256"),
        "base_output": base_out,
        "candidate_output": cand_out,
        "rollback_exact_match": True,
    }
    ok(
        f"J3.c: live Base -> Candidate ({cand_adapter_id}) -> "
        f"Rollback exact match verified"
    )

    # J3.d: Independent held-out generation evaluation (Base vs Candidate).
    base_eval_proc = run_cmd(
        [
            tv_train,
            "eval",
            "--task",
            "generation",
            "--model",
            str(hf_model),
            "--dataset",
            str(eval_path),
        ]
    )
    cand_eval_proc = run_cmd(
        [
            tv_train,
            "eval",
            "--task",
            "generation",
            "--model",
            str(hf_model),
            "--adapter",
            str(lora_dir_a),
            "--dataset",
            str(eval_path),
        ]
    )
    base_eval = parse_kv_line(base_eval_proc.stdout)
    cand_eval = parse_kv_line(cand_eval_proc.stdout)
    base_vl = float(base_eval["val_loss"])
    cand_vl = float(cand_eval["val_loss"])
    if not (cand_vl < base_vl):
        fail(f"J3.d: candidate held-out val_loss did not improve: {base_vl} -> {cand_vl}")
    report["j3_eval"] = {
        "base_val_loss": base_vl,
        "base_ppl": float(base_eval["ppl"]),
        "base_exact_matches": int(base_eval["exact_matches"]),
        "candidate_val_loss": cand_vl,
        "candidate_ppl": float(cand_eval["ppl"]),
        "candidate_exact_matches": int(cand_eval["exact_matches"]),
        "total": int(cand_eval["total"]),
    }
    ok(
        f"J3.d: independent held-out eval val_loss {base_vl:.4f} -> {cand_vl:.4f}, "
        f"exact_matches {base_eval['exact_matches']}/{base_eval['total']} -> "
        f"{cand_eval['exact_matches']}/{cand_eval['total']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tensvode J1/J2/J3 RSI end-to-end verification suite."
    )
    parser.add_argument("--tv", default="tv", help="Path to `tv` binary")
    parser.add_argument("--tv-train", default="tv-train", help="Path to `tv-train` binary")
    parser.add_argument(
        "--ink2-model",
        type=Path,
        default=None,
        help="Optional real inference model directory (e.g. Inkling-2-Mini) for J1 chat/tool test",
    )
    parser.add_argument(
        "--hf-model",
        type=Path,
        required=True,
        help="HF safetensors model directory (e.g. SmolLM2-135M-Instruct) for J2/J3",
    )
    parser.add_argument(
        "--wrong-base-model",
        type=Path,
        default=None,
        help="Optional second HF model directory to verify cross-base adapter rejection",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Training backend passed explicitly to tv-train lora (default: cpu)",
    )
    parser.add_argument(
        "--target-layer",
        default="gqa_blocks.last.o_proj",
        help="LoRA target layer (default: gqa_blocks.last.o_proj)",
    )
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--port-base", type=int, default=18180)
    parser.add_argument("--ready-timeout", type=int, default=120)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    created_tmp = args.work_dir is None
    work_dir = (
        Path(tempfile.mkdtemp(prefix="tensvode-rsi-verify-"))
        if created_tmp
        else args.work_dir
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "target_layer": args.target_layer,
        "rank": args.rank,
        "steps": args.steps,
        "lr": args.lr,
    }

    try:
        verify_j1_demo_and_guards(
            args.tv, args.port_base, args.ready_timeout, work_dir, report
        )
        if args.ink2_model is not None:
            verify_j1_real_ink2(
                args.tv,
                args.ink2_model,
                args.port_base + 1,
                args.ready_timeout,
                work_dir,
                report,
            )
        verify_j2_and_j3(
            args.tv,
            args.tv_train,
            args.hf_model,
            args.wrong_base_model,
            args.backend,
            args.target_layer,
            args.rank,
            args.steps,
            args.lr,
            args.port_base + 2,
            args.ready_timeout,
            work_dir,
            report,
        )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("\n=== ALL J1/J2/J3 CHECKS PASSED ===")
        print(json.dumps(report, indent=2))
    finally:
        if created_tmp and not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
