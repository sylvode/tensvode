#!/usr/bin/env python3
"""Live cross-process Tensvode verification & 1M context baseline probe.

Exercises a live `tv serve` instance across:
1. Extended J1 identity digests on `GET /health` and `GET /v1/models`
   (`compose_graph_sha256`, `jev_head_sha256`, `quant_codec`, `abliteration_patch_sha256`).
2. Mandatory 1M (`1,048,576`) context baseline check and explicit reporting of any
   model/hardware ceiling below 1M.
3. `POST /v1/decisions` using both PRX (`options` + `query_kind` + `state`) and
   TypeSafe/Tensvode (`candidates`) request schemas.
4. First-token `logprobs` on `POST /v1/chat/completions` (non-stream + SSE) and
   `POST /v1/completions` (PRX/localdive fallback format).
5. Raw 24-byte binary TCP (`tv-tcp/v1`) handshake, `StateTick (0x11)` ->
   `JevPreJudge (0x12)` + `ActionStreamLine (0x13)`, `TextInputDelta (0x03)` ->
   `TextOutputDelta (0x07)`, `ControlInterrupt (0x06)`, and `SessionClose (0x10)`.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BASELINE_CONTEXT_1M = 1_048_576
WIRE_MAGIC = b"TV"
WIRE_VERSION_V1 = 0x01
WIRE_HEADER_FMT = "!2sBBHBBIIQ"
WIRE_HEADER_LEN = 24

FRAME_SESSION_INIT = 0x01
FRAME_SESSION_READY = 0x02
FRAME_TEXT_INPUT_DELTA = 0x03
FRAME_CONTROL_INTERRUPT = 0x06
FRAME_TEXT_OUTPUT_DELTA = 0x07
FRAME_PING = 0x0B
FRAME_PONG = 0x0C
FRAME_ERROR = 0x0D
FRAME_SESSION_CLOSE = 0x10
FRAME_STATE_TICK = 0x11
FRAME_JEV_PREJUDGE = 0x12
FRAME_ACTION_STREAM_LINE = 0x13

FLAG_END_OF_TURN = 0x0001
FLAG_URGENT_CTRL = 0x0004
TRACK_CONTROL = 0
TRACK_TEXT_OUT = 1
CODEC_UTF8_JSON = 0


def http_json(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = raw
            return resp.status, resp_headers, parsed
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        return err.code, {k.lower(): v for k, v in err.headers.items()}, raw


def encode_frame(
    kind: int,
    payload: bytes,
    seq: int,
    flags: int = 0,
    track_id: int = TRACK_CONTROL,
    codec_id: int = CODEC_UTF8_JSON,
    pts_us: int | None = None,
) -> bytes:
    ts = int(time.time() * 1_000_000) if pts_us is None else pts_us
    hdr = struct.pack(
        WIRE_HEADER_FMT,
        WIRE_MAGIC,
        WIRE_VERSION_V1,
        kind,
        flags,
        track_id,
        codec_id,
        seq,
        len(payload),
        ts,
    )
    return hdr + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        chunk = sock.recv(n - len(chunks))
        if not chunk:
            raise EOFError(f"unexpected EOF after {len(chunks)}/{n} bytes")
        chunks.extend(chunk)
    return bytes(chunks)


def read_frame(sock: socket.socket) -> tuple[int, int, int, bytes]:
    raw_hdr = recv_exact(sock, WIRE_HEADER_LEN)
    magic, ver, kind, flags, track_id, _codec, _seq, plen, _pts = struct.unpack(
        WIRE_HEADER_FMT, raw_hdr
    )
    if magic != WIRE_MAGIC or ver != WIRE_VERSION_V1:
        raise ValueError(f"invalid tv-tcp/v1 header magic={magic!r} ver={ver}")
    payload = recv_exact(sock, plen) if plen > 0 else b""
    return kind, flags, track_id, payload


def run_tv_tcp_probe(host: str, port: int, api_key: str | None) -> dict[str, Any]:
    sock = socket.create_connection((host, port), timeout=10.0)
    sock.settimeout(10.0)
    try:
        init_obj: dict[str, Any] = {
            "max_tokens": 8,
            "temperature": 0.0,
            "enable_thinking": False,
            "system_prompt": "You are a concise voice assistant.",
        }
        if api_key:
            init_obj["api_key"] = api_key
        sock.sendall(
            encode_frame(
                FRAME_SESSION_INIT,
                json.dumps(init_obj).encode("utf-8"),
                seq=1,
            )
        )
        kind, _flags, _track, payload = read_frame(sock)
        if kind != FRAME_SESSION_READY:
            raise AssertionError(
                f"expected SessionReady (0x02), got 0x{kind:02x}: {payload!r}"
            )

        # StateTick (0x11) -> JevPreJudge (0x12) + ActionStreamLine (0x13)
        tick_payload = json.dumps(
            {
                "frame_rev": 1,
                "partial_text": "confirm deployment status",
                "options": ["confirm", "cancel"],
                "act_min_confidence": 0.1,
            }
        ).encode("utf-8")
        t0 = time.perf_counter()
        sock.sendall(encode_frame(FRAME_STATE_TICK, tick_payload, seq=2))
        pj_kind, _, _, pj_raw = read_frame(sock)
        pj_rtt_ms = (time.perf_counter() - t0) * 1000.0
        if pj_kind != FRAME_JEV_PREJUDGE:
            raise AssertionError(
                f"expected JevPreJudge (0x12), got 0x{pj_kind:02x}: {pj_raw!r}"
            )
        pj_json = json.loads(pj_raw.decode("utf-8"))
        assert pj_json.get("frame_rev") == 1
        assert pj_json.get("schema") == "tv-compose-jev-v2"

        act_kind, _, _, act_raw = read_frame(sock)
        if act_kind != FRAME_ACTION_STREAM_LINE:
            raise AssertionError(
                f"expected ActionStreamLine (0x13), got 0x{act_kind:02x}: {act_raw!r}"
            )
        act_json = json.loads(act_raw.decode("utf-8"))
        assert act_json.get("frame_rev") == 1
        assert str(act_json.get("line", "")).startswith("ACT ")

        # Backward-compatible TextInputDelta -> TextOutputDelta (Aura voice path)
        t_txt = time.perf_counter()
        sock.sendall(
            encode_frame(
                FRAME_TEXT_INPUT_DELTA,
                b"ping",
                seq=3,
                flags=FLAG_END_OF_TURN,
                track_id=TRACK_TEXT_OUT,
            )
        )
        text_chunks: list[str] = []
        ttft_ms: float | None = None
        for _ in range(128):
            fk, fflags, _, fpayload = read_frame(sock)
            if fk == FRAME_TEXT_OUTPUT_DELTA:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_txt) * 1000.0
                if fpayload:
                    text_chunks.append(fpayload.decode("utf-8", errors="replace"))
                if fflags & FLAG_END_OF_TURN:
                    break
            elif fk == FRAME_ERROR:
                raise AssertionError(f"tv-tcp/v1 error frame: {fpayload!r}")
        else:
            raise AssertionError("did not observe TextOutputDelta END_OF_TURN")

        # ControlInterrupt (0x06) + SessionClose (0x10)
        sock.sendall(
            encode_frame(
                FRAME_CONTROL_INTERRUPT,
                b'{"reason":"barge_in_probe"}',
                seq=4,
                flags=FLAG_URGENT_CTRL,
            )
        )
        sock.sendall(encode_frame(FRAME_SESSION_CLOSE, b"", seq=5))
        return {
            "ok": True,
            "jev_prejudge_rtt_ms": round(pj_rtt_ms, 3),
            "jev_prejudge_decision_ms": pj_json.get("decision_ms"),
            "action_line": act_json.get("line"),
            "text_turn_ttft_ms": round(ttft_ms or 0.0, 3),
            "text_turn_chunks": len(text_chunks),
        }
    finally:
        sock.close()


def verify_endpoint(
    base_url: str,
    api_key: str | None,
    require_1m: bool,
    require_non_demo: bool,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    root = f"{parsed.scheme}://{host}:{port}"

    st, health_hdrs, health = http_json(f"{root}/health", api_key=api_key)
    assert st == 200 and isinstance(health, dict), f"/health failed: {st} {health}"
    for key in (
        "base_sha256",
        "compose_graph_sha256",
        "jev_head_sha256",
        "quant_codec",
        "abliteration_patch_sha256",
        "tcp_ws_ready",
    ):
        assert key in health, f"/health missing J1 field `{key}`"
    assert isinstance(health["jev_head_sha256"], str) and len(health["jev_head_sha256"]) == 64

    st, _, models = http_json(f"{root}/v1/models", api_key=api_key)
    assert st == 200 and isinstance(models, dict), f"/v1/models failed: {st} {models}"
    m0 = models["data"][0]
    model_id = m0["id"]
    ctx_len = int(m0.get("context_length") or 0)
    is_demo = bool(m0.get("is_demo_model", health.get("is_demo_model", False)))
    if require_non_demo and is_demo:
        raise AssertionError(f"formal eval requires non-demo model, got {model_id}")

    ctx_status = (
        "meets_1m_baseline"
        if ctx_len >= BASELINE_CONTEXT_1M
        else "hardware_or_model_ceiling_below_1m"
    )
    if require_1m and ctx_len < BASELINE_CONTEXT_1M:
        raise AssertionError(
            f"model context_length={ctx_len} < mandatory 1M baseline ({BASELINE_CONTEXT_1M})"
        )

    # 1. POST /v1/decisions (PRX `options` + `query_kind` + `state` schema)
    st, _, dec_prx = http_json(
        f"{root}/v1/decisions",
        method="POST",
        api_key=api_key,
        body={
            "model": model_id,
            "query_kind": "for_me",
            "prompt": "Deterministic J1 System-1 decision probe: select whether this probe targets this endpoint.",
            "options": ["yes", "no"],
            "act_min_confidence": 0.5,
            "state": {"frame_rev": 1},
        },
    )
    assert st == 200 and isinstance(dec_prx, dict), f"PRX /v1/decisions failed: {st} {dec_prx}"
    assert len(dec_prx["probs"]) == 2
    assert abs(sum(dec_prx["probs"]) - 1.0) <= 1e-3
    assert dec_prx.get("query_kind") == "for_me"
    assert dec_prx.get("best_option") in ("yes", "no")

    # 2. POST /v1/decisions (Tensvode/TypeSafe `candidates` schema)
    st, _, dec_tv = http_json(
        f"{root}/v1/decisions",
        method="POST",
        api_key=api_key,
        body={
            "model": model_id,
            "prompt": "ALERT ssh root brute force from 203.0.113.5",
            "candidates": ["allow", "block_ip", "escalate"],
            "act_min_confidence": 0.25,
        },
    )
    assert st == 200 and isinstance(dec_tv, dict), f"TV /v1/decisions failed: {st} {dec_tv}"
    assert len(dec_tv["probs"]) == 3
    assert abs(sum(dec_tv["probs"]) - 1.0) <= 1e-3

    # 3. POST /v1/chat/completions with first-token logprobs
    st, _, chat_lp = http_json(
        f"{root}/v1/chat/completions",
        method="POST",
        api_key=api_key,
        body={
            "model": model_id,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
            "stream": False,
        },
    )
    assert st == 200 and isinstance(chat_lp, dict), f"chat logprobs failed: {st} {chat_lp}"
    lp_content = chat_lp["choices"][0]["logprobs"]["content"]
    assert len(lp_content) == 1 and len(lp_content[0]["top_logprobs"]) == 5

    # 4. POST /v1/completions with integer logprobs (PRX/localdive fallback)
    st, _, cmpl_lp = http_json(
        f"{root}/v1/completions",
        method="POST",
        api_key=api_key,
        body={
            "model": model_id,
            "prompt": "A: yes\nB: no\nAnswer: ",
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 4,
            "stream": False,
        },
    )
    assert st == 200 and isinstance(cmpl_lp, dict), f"completions logprobs failed: {st} {cmpl_lp}"
    top_map = cmpl_lp["choices"][0]["logprobs"]["top_logprobs"][0]
    assert isinstance(top_map, dict) and len(top_map) == 4

    # 5. Raw binary tv-tcp/v1 probe (when tcp_ws_ready is true)
    tv_tcp_res: dict[str, Any] = {"skipped": True}
    if health.get("tcp_ws_ready"):
        rt_hdr = health_hdrs.get("x-tensvode-realtime", "")
        assert "tv-tcp/v1" in rt_hdr, (
            f"tcp_ws_ready=true but X-Tensvode-Realtime missing tv-tcp/v1: {rt_hdr!r}"
        )
        tv_tcp_res = run_tv_tcp_probe(host, port, api_key)

    return {
        "schema": "tv-live-verification-receipt/v1",
        "endpoint": root,
        "model_id": model_id,
        "backend": health.get("backend"),
        "is_demo_model": is_demo,
        "context_baseline_target": BASELINE_CONTEXT_1M,
        "observed_context_length": ctx_len,
        "context_1m_status": ctx_status,
        "tv_max_seq_len_env": os.environ.get("TV_MAX_SEQ_LEN"),
        "j1_identity": {
            "base_sha256": health.get("base_sha256"),
            "compose_graph_sha256": health.get("compose_graph_sha256"),
            "jev_head_sha256": health.get("jev_head_sha256"),
            "quant_codec": health.get("quant_codec"),
            "abliteration_patch_sha256": health.get("abliteration_patch_sha256"),
        },
        "realtime_capabilities": {
            "tcp_ws_ready": health.get("tcp_ws_ready"),
            "quic_udp_ready": health.get("quic_udp_ready"),
            "webtransport_ready": health.get("webtransport_ready"),
            "x_tensvode_realtime": health_hdrs.get("x-tensvode-realtime"),
        },
        "decisions_prx_options": {
            "probs": dec_prx["probs"],
            "best_option": dec_prx.get("best_option"),
            "decision_ms": dec_prx.get("decision_ms"),
        },
        "decisions_candidates": {
            "probs": dec_tv["probs"],
            "best_option": dec_tv.get("best_option"),
            "decision_ms": dec_tv.get("decision_ms"),
        },
        "chat_logprobs_top_k": len(lp_content[0]["top_logprobs"]),
        "completions_logprobs_top_k": len(top_map),
        "tv_tcp_v1": tv_tcp_res,
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live tv serve J1, /v1/decisions, logprobs, tv-tcp/v1, and 1M context baseline.")
    parser.add_argument("--url", default="http://127.0.0.1:18080", help="Base URL of running tv serve")
    parser.add_argument("--api-key", default=os.environ.get("TV_API_KEY"), help="Optional Bearer API key")
    parser.add_argument("--require-1m", action="store_true", help="Fail if observed context_length < 1,048,576")
    parser.add_argument("--require-non-demo", action="store_true", help="Fail if server reports demo/tier0 model")
    parser.add_argument("--out", help="Optional output JSON receipt path")
    args = parser.parse_args()

    receipt = verify_endpoint(
        base_url=args.url,
        api_key=args.api_key,
        require_1m=args.require_1m,
        require_non_demo=args.require_non_demo,
    )
    rendered = json.dumps(receipt, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
