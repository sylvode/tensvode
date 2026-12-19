#!/usr/bin/env python3
"""Negative-control unit tests for verify_1m_context_baseline.py (Audit-19 F01)."""
from __future__ import annotations

import unittest
from unittest import mock

import verify_1m_context_baseline as v1m


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64


def _make_mock_http(
    *,
    base_sha: str = SHA_A,
    probs_prx: list[float] | None = None,
    chat_top_lp: list[dict] | None = None,
    tcp_ready: bool = True,
    source: str = "tvqpack-v1",
    adapter_sha: str = SHA_B,
    jev_head_source: str = "embedded",
):
    probs_prx = [0.7, 0.3] if probs_prx is None else probs_prx
    chat_top_lp = (
        [{"token": f"t{i}", "logprob": -0.2 * (i + 1)} for i in range(5)]
        if chat_top_lp is None
        else chat_top_lp
    )

    def _fake_http(url: str, method: str = "GET", body=None, api_key=None, timeout=15.0):
        if url.endswith("/health"):
            return (
                200,
                {"x-tensvode-realtime": "tv-tcp/v1"} if tcp_ready else {},
                {
                    "source": source,
                    "base_sha256": base_sha,
                    "adapter_sha256": adapter_sha,
                    "compose_graph_sha256": SHA_B,
                    "jev_head_sha256": SHA_C,
                    "jev_head_source": jev_head_source,
                    "writeback_enabled": True,
                    "writeback_site": "layer=17 pass=2",
                    "quant_codec": "tvq.inkling2.mixed_2bpw_ste_v1",
                    "abliteration_patch_sha256": SHA_D,
                    "tcp_ws_ready": tcp_ready,
                    "is_demo_model": False,
                },
            )
        if url.endswith("/v1/models"):
            return (
                200,
                {},
                {"data": [{"id": "real-model", "context_length": 1_048_576, "is_demo_model": False}]},
            )
        if url.endswith("/v1/decisions"):
            if body and "options" in body:
                return 200, {}, {"probs": probs_prx, "query_kind": "for_me", "best_option": "yes", "decision_ms": 1.2}
            return 200, {}, {"probs": [0.2, 0.7, 0.1], "best_option": "block_ip", "decision_ms": 1.3}
        if url.endswith("/v1/chat/completions"):
            return (
                200,
                {},
                {"choices": [{"logprobs": {"content": [{"token": "ok", "logprob": -0.1, "top_logprobs": chat_top_lp}]}}]},
            )
        if url.endswith("/v1/completions"):
            return (
                200,
                {},
                {"choices": [{"logprobs": {"top_logprobs": [{"A": -0.1, "B": -1.2, "C": -2.3, "D": -3.4}]}}]},
            )
        raise AssertionError(f"unexpected URL {url}")

    return _fake_http


class Verify1MNegativeControlTests(unittest.TestCase):
    def test_rejects_out_of_range_probs(self) -> None:
        with mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(probs_prx=[2.0, -1.0])):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint("http://127.0.0.1:18080", None, require_1m=True, require_non_demo=True)

    def test_rejects_empty_topk_entries(self) -> None:
        with mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(chat_top_lp=[{}, {}, {}, {}, {}])):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint("http://127.0.0.1:18080", None, require_1m=True, require_non_demo=True)

    def test_rejects_empty_base_digest(self) -> None:
        with mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(base_sha="")):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint("http://127.0.0.1:18080", None, require_1m=True, require_non_demo=True)

    def test_rejects_skipped_tcp_under_non_demo(self) -> None:
        with mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(tcp_ready=False)):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint("http://127.0.0.1:18080", None, require_1m=True, require_non_demo=True)

    def test_rejects_external_manifest_mismatch(self) -> None:
        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http()),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint(
                    "http://127.0.0.1:18080",
                    None,
                    require_1m=True,
                    require_non_demo=True,
                    expected_manifest={"jev_head_sha256": "0" * 64},
                )

    def test_valid_passes_and_distinguishes_declared_vs_executed_1m(self) -> None:
        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http()),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            rec = v1m.verify_endpoint(
                "http://127.0.0.1:18080",
                None,
                require_1m=True,
                require_non_demo=True,
                expected_manifest={"base_sha256": SHA_A, "jev_head_sha256": SHA_C},
            )
            self.assertEqual(rec["status"], "PASS")
            self.assertTrue(rec["external_manifest_verified"])
            self.assertTrue(rec["context_capability_1m"])
            self.assertFalse(rec["executed_1m_forward"])
            self.assertEqual(rec["context_1m_status"], "declared_1m_capability_only")

    def test_fused_stage5_acceptance_lock_rejects_gguf_none_adapter_and_sidecar(self) -> None:
        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(source="gguf")),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint(
                    "http://127.0.0.1:18080",
                    None,
                    require_1m=True,
                    require_non_demo=True,
                    require_fused_tvqpack=True,
                )

        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(adapter_sha="none")),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint(
                    "http://127.0.0.1:18080",
                    None,
                    require_1m=True,
                    require_non_demo=True,
                    require_fused_tvqpack=True,
                )

        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http(jev_head_source="sidecar")),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            with self.assertRaises(AssertionError):
                v1m.verify_endpoint(
                    "http://127.0.0.1:18080",
                    None,
                    require_1m=True,
                    require_non_demo=True,
                    require_fused_tvqpack=True,
                )

        with (
            mock.patch.object(v1m, "http_json", side_effect=_make_mock_http()),
            mock.patch.object(v1m, "run_tv_tcp_probe", return_value={"ok": True}),
        ):
            rec = v1m.verify_endpoint(
                "http://127.0.0.1:18080",
                None,
                require_1m=True,
                require_non_demo=True,
                require_fused_tvqpack=True,
            )
            self.assertEqual(rec["status"], "PASS")
            self.assertTrue(rec["fused_tvqpack_acceptance_locked"])
            self.assertEqual(rec["source"], "tvqpack-v1")
            self.assertEqual(rec["jev_head_source"], "embedded")


if __name__ == "__main__":
    unittest.main()
