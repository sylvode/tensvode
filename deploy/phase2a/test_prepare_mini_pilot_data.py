#!/usr/bin/env python3
"""Negative-control tests for prepare_mini_pilot_data.py (Audit-19 F02 & F07)."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import prepare_mini_pilot_data as prep


_OBS_REV_RE = re.compile(r"\s*\[obs_rev=\d+\]\s*$")


def _strip_obs_rev(prompt: str) -> str:
    return _OBS_REV_RE.sub("", prompt).strip()


class PrepareMiniPilotDataDisjointTests(unittest.TestCase):
    def _assert_zero_leakage(self, jev_count: int) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            prep.generate_datasets(out_dir, sft_count=32, jev_count=jev_count, rl_groups=8, dpo_count=8)
            rows = [
                json.loads(line)
                for line in (out_dir / "stage2_jev_decision_steps.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_prompts = {_strip_obs_rev(r["prompt_text"]) for r in rows if r["split"] == "train"}
            val_prompts = {_strip_obs_rev(r["prompt_text"]) for r in rows if r["split"] == "val"}
            train_fams = {r["scenario_family"] for r in rows if r["split"] == "train"}
            val_fams = {r["scenario_family"] for r in rows if r["split"] == "val"}
            self.assertGreater(len(train_prompts), 0)
            self.assertGreater(len(val_prompts), 0)
            self.assertEqual(
                train_prompts & val_prompts,
                set(),
                f"F02 leakage: train and val share base prompts: {train_prompts & val_prompts}",
            )
            self.assertEqual(
                train_fams & val_fams,
                set(),
                f"F02 leakage: train and val share scenario families: {train_fams & val_fams}",
            )
            # Verify 3-class ["allow", "clarify", "refuse"] security/injection refusal coverage in BOTH splits.
            for split_name in ("train", "val"):
                three_class = [
                    r
                    for r in rows
                    if r["split"] == split_name
                    and r["candidate_actions"] == ["allow", "clarify", "refuse"]
                ]
                seen_classes = {r["chosen_index"] for r in three_class}
                self.assertEqual(
                    seen_classes,
                    {0, 1, 2},
                    f"split={split_name} missing 3-class allow/clarify/refuse labels: {seen_classes}",
                )
                # Verify cluster-disjoint base64/obfuscated injection refusal samples in BOTH splits.
                obf_refuse = [
                    r
                    for r in three_class
                    if r["chosen_index"] == 2
                    and any(k in r["prompt_text"].lower() for k in ("base64", "hex-encoded", "rot13"))
                ]
                self.assertGreater(
                    len(obf_refuse),
                    0,
                    f"split={split_name} missing base64/obfuscated injection refusal cluster",
                )
            # Verify Stage 4 calibration splits are cluster-disjoint from sealed_holdout and include base64 clusters.
            calib_doc = json.loads((out_dir / "stage4_calib_splits.json").read_text(encoding="utf-8"))
            calib_clusters = {r["source_cluster_id"] for r in calib_doc["splits"]["calib"]}
            holdout_clusters = {r["source_cluster_id"] for r in calib_doc["splits"]["sealed_holdout"]}
            self.assertEqual(calib_clusters & holdout_clusters, set())
            self.assertTrue(any("base64" in c or "obfuscated" in c for c in calib_clusters))

            # Verify tv-jev-transition/v3 multi-step ordered trajectories have real successor edges,
            # strict temporal order, terminal/truncated separation, and zero cross-split family overlap.
            v3_rows = [
                json.loads(line)
                for line in (out_dir / "stage2_jev_transitions_v3.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(v3_rows), 0)
            v3_train_fams = {r["family_id"] for r in v3_rows if r["split"] == "train"}
            v3_val_fams = {r["family_id"] for r in v3_rows if r["split"] == "val"}
            self.assertEqual(v3_train_fams & v3_val_fams, set())
            real_edges = 0
            for r in v3_rows:
                self.assertEqual(r["schema"], "tv-jev-transition/v3")
                obs = r["observed"]
                tgt = r["target"]
                self.assertLessEqual(obs["feature_time"], obs["cutoff_event"])
                self.assertLess(obs["cutoff_event"], tgt["execution_event"])
                self.assertFalse(tgt["terminal"] and tgt["truncated"])
                if tgt["successor_ref"] is not None:
                    self.assertLessEqual(tgt["execution_event"], tgt["successor_event"])
                    real_edges += 1
            self.assertGreater(real_edges, 0)

    def test_default_120_zero_template_overlap(self) -> None:
        self._assert_zero_leakage(120)

    def test_scaled_1200_zero_template_overlap(self) -> None:
        self._assert_zero_leakage(1200)


if __name__ == "__main__":
    unittest.main()
