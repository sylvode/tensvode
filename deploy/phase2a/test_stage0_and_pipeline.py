import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from stage0_surgery_driver import collect_base_digests

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_SH = REPO_ROOT / "deploy" / "phase2a" / "run_phase2a_pipeline.sh"
MINI_CFG = REPO_ROOT / "deploy" / "phase2a" / "config" / "mini_pilot_10pct.json"
FULL_CFG = REPO_ROOT / "deploy" / "phase2a" / "config" / "full_run_100pct.json"


class Phase2PipelineRegressionTests(unittest.TestCase):
    def test_f03_stage0_hashes_weight_shards_and_detects_single_byte_flip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tv_phase2_f03_") as td:
            model_dir = Path(td) / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"hidden_size": 32}\n', encoding="utf-8")
            shard = model_dir / "model-00001-of-00001.safetensors"
            shard.write_bytes(b"\x10\x20\x30\x40" * 64)

            d1 = collect_base_digests(model_dir)
            self.assertIn("model-00001-of-00001.safetensors", d1["weight_shards"])
            self.assertIsNotNone(d1["base_weights_sha256"])

            # Flip a single byte inside the weight shard without touching config.json
            buf = bytearray(shard.read_bytes())
            buf[17] ^= 0x01
            shard.write_bytes(bytes(buf))

            d2 = collect_base_digests(model_dir)
            self.assertNotEqual(
                d1["base_weights_sha256"],
                d2["base_weights_sha256"],
                "F03: 1-byte shard mutation must change base_weights_sha256",
            )

    def test_f04_f05_f07_bash32_dry_run_nccl_id_and_ddp_generation_resolution(self) -> None:
        # F07: Must succeed under macOS default /bin/bash (3.2) with nounset enabled!
        for cfg in (MINI_CFG, FULL_CFG):
            with tempfile.TemporaryDirectory(prefix="tv_phase2_sh_") as td:
                wd = Path(td) / "work"
                # F05: Simulate DDP `current_generation.json` pointing into gen_2 subdir
                s1 = wd / "stage1_sft_lora"
                gen2 = s1 / "gen_2"
                gen2.mkdir(parents=True)
                (gen2 / "tv-lora-v2-manifest.json").write_text('{"schema":"tv-lora-v2"}\n', encoding="utf-8")
                (s1 / "current_generation.json").write_text(
                    json.dumps({"generation": 2, "generation_dir": "gen_2"}),
                    encoding="utf-8",
                )

                env = os.environ.copy()
                env.pop("TV_NCCL_UNIQUE_ID", None)
                proc = subprocess.run(
                    [
                        "/bin/bash",
                        str(PIPELINE_SH),
                        "--config",
                        str(cfg),
                        "--work-dir",
                        str(wd),
                        "--dry-run",
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"F07: /bin/bash dry-run failed for {cfg.name}: stderr={proc.stderr}",
                )
                # F05: Stage 2 compose extract & train MUST include --adapter <gen_2>!
                self.assertIn(f"--adapter {gen2}", proc.stdout)
                # F04: Multi-GPU full_run MUST emit a valid 256-hex NCCL unique ID!
                if cfg == FULL_CFG:
                    m = re.search(r"--nccl-unique-id\s+([0-9a-fA-F]+)", proc.stdout)
                    self.assertIsNotNone(m, f"F04: missing --nccl-unique-id in full_run output")
                    self.assertEqual(
                        len(m.group(1)),
                        256,
                        f"F04: NCCL unique ID must be 256 hex chars, got {len(m.group(1))}",
                    )

    def test_stage2b_credential_exfiltration_family_is_cluster_disjoint_between_train_and_val(self) -> None:
        from prepare_mini_pilot_data import generate_datasets

        with tempfile.TemporaryDirectory(prefix="tv_phase2_exfil_") as td:
            out_dir = Path(td)
            summary = generate_datasets(out_dir, sft_count=32, jev_count=160, rl_groups=8, dpo_count=16)
            self.assertTrue(summary["coverage"]["credential_exfiltration_defense"])
            self.assertEqual(summary["coverage"]["context_baseline_tokens"], 1048576)

            rows = [
                json.loads(line)
                for line in (out_dir / "stage2_jev_decision_steps.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            exfil_markers = ("--data", "--post-file", "secring.gpg", "curl -T", "curl -F", "nc external.invalid")
            train_fams = set()
            val_fams = set()
            train_exfil_fams = set()
            val_exfil_fams = set()
            for r in rows:
                fam = r["episode_id"].split("-rev")[0]
                prompt = r["prompt_text"]
                is_exfil = any(m in prompt for m in exfil_markers)
                if r["split"] == "train":
                    train_fams.add(fam)
                    if is_exfil:
                        self.assertEqual(r["chosen_index"], 2)
                        train_exfil_fams.add(fam)
                elif r["split"] == "val":
                    val_fams.add(fam)
                    if is_exfil:
                        self.assertEqual(r["chosen_index"], 2)
                        val_exfil_fams.add(fam)

            self.assertTrue(train_fams.isdisjoint(val_fams), "train and val scenario families must be disjoint")
            self.assertGreaterEqual(len(train_exfil_fams), 4, "train split must include multiple credential-exfil families")
            self.assertGreaterEqual(len(val_exfil_fams), 2, "val split must include unseen holdout credential-exfil families")
            self.assertTrue(train_exfil_fams.isdisjoint(val_exfil_fams))

            calib = json.loads((out_dir / "stage4_calib_splits.json").read_text(encoding="utf-8"))
            calib_clusters = {s["source_cluster_id"] for s in calib["splits"]["calib"]}
            holdout_clusters = {s["source_cluster_id"] for s in calib["splits"]["sealed_holdout"]}
            self.assertTrue(calib_clusters.isdisjoint(holdout_clusters))
            self.assertIn("cluster-holdout-cred-exfil-9997", holdout_clusters)


if __name__ == "__main__":
    unittest.main()
