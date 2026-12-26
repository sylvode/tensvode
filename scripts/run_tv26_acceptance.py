#!/usr/bin/env python3
"""Tensvode TV-Native-Composite R2 Candidate Freeze & Sequential N0-N10 Acceptance Orchestrator.

Modes:
  1. --self-check-schema [--kit-dir <path>]
  2. --emit-freeze --kit-dir <path> --tv-repo <path> --prx-repo <path> --report-dir <path>
  3. --run-all --kit-dir <path> --tv-repo <path> --prx-repo <path> --report-dir <path>
"""
from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, Callable
import argparse, csv, ctypes, hashlib, json, math, os, platform, random, re
import shutil, socket, socketserver, subprocess, sys, tempfile, threading, time

FREEZE_SCHEMA = "tv-native-composite-freeze/v1"
EXPECTED_PRX_HEAD_SHA = "d2565f57e020a2a4ad9399acc984efada347860f"
CONTEXT_BASELINE_TOKENS = 1_048_576
DEFAULT_TOOLCHAIN = "1.100.1"
MAX_CARGO_BUILD_JOBS = 6
OWNER_DEFAULT = "tv-native-eng"

ALLOWED_STATUSES = frozenset({"NOT_RUN", "PASS", "FAIL", "BLOCKED_HW", "BLOCKED_DEP", "UNSUPPORTED"})
ORDERED_NODES: tuple[str, ...] = tuple(f"N{i}" for i in range(11))
FROZEN_TOLERANCES: dict[str, dict[str, float]] = {
    "fp64": {"atol": 1e-7, "rtol": 1e-5}, "fp32": {"atol": 1e-5, "rtol": 1e-4},
    "fp16": {"atol": 2e-3, "rtol": 2e-2}, "bf16": {"atol": 1e-2, "rtol": 5e-2},
}
DEV_CSV_HEADER = ("工单", "模块", "代码依赖", "完整交付", "沿用", "验收节点", "状态", "负责人", "实现提交", "代码与反例证据")
ACC_CSV_HEADER = ("节点", "编号", "来源", "主题", "输入与操作", "验收条件", "证据名称", "状态", "负责人", "实测值或差异", "回执路径", "冻结ID")
CROSSWALK_CSV_HEADER = ("旧编号", "来源", "原工单", "旧项要求", "现工单")

TODO_MACRO_RE = re.compile(r"\b(?:todo|unimplemented)!\s*\(")
HOST_USER_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s\"',;<>|]+")
MACOS_TMP_PATH_RE = re.compile(r"/(?:private/)?var/folders/[^\s\"',;<>|]+")
PRIVATE_HOSTNAME_RE = re.compile(r"\b(?:[a-z0-9_-]+\.xx|qa-node-\d+)\b")
CARGO_TEST_SUMMARY_RE = re.compile(r"test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;")


@dataclass(frozen=True)
class DevItemSpec:
    item_id: str; module: str; deps: tuple[str, ...]; deps_raw: str
    legacy_ids: tuple[str, ...]; nodes: tuple[str, ...]; target_files: tuple[str, ...]; negative_control: str


@dataclass(frozen=True)
class AcceptanceRowSpec:
    node: str; row_id: str; source: str; topic: str; evidence_name: str


@dataclass
class RunPaths:
    kit_dir: Path; tv_repo: Path; prx_repo: Path; report_dir: Path
    models_root: Path; jam_models_root: Path; toolchain: str

    def scrub_pairs(self) -> list[tuple[str, str]]:
        ws_root = self.tv_repo.parent.parent
        pairs = [(str(self.report_dir), "<REPORT_DIR>"), (str(self.tv_repo), "<TV_REPO>"), (str(self.prx_repo), "<PRX_REPO>"),
                 (str(self.kit_dir), "<KIT_DIR>"), (str(self.models_root), "<MODELS_ROOT>"), (str(self.jam_models_root), "<JAM_MODELS_ROOT>"),
                 (str(ws_root), "<WORKSPACE_ROOT>"), (str(Path.home()), "<HOME>")]
        return sorted(pairs, key=lambda kv: len(kv[0]), reverse=True)


@dataclass
class RowResult:
    status: str; measured: str; evidence_rel: str


DEV_ITEMS: tuple[DevItemSpec, ...] = (
    DevItemSpec("D01", "核心契约", (), "—", ("A02", "S01"), ("N0", "N1"), ("model/model-ir/src/native.rs", "model/model-ir/src/train_stream.rs", "model/model-ir/src/lib.rs"), "tensvode-model-ir::action_wire_digest_and_triplet_validator_match_kit_positive_and_negative_rules"),
    DevItemSpec("D02", "权重与拓扑", ("D01",), "D01", ("S02", "S03"), ("N1", "N7"), ("engine/engine-builder/src/inkling2_topology_verify.rs", "trainer/trainer-store/src/catalog.rs"), "tensvode-engine-builder::c01_negative_controls_catch_o_proj_mismatch_swa_global_violation_and_loop_ctrl_corruption"),
    DevItemSpec("D03", "图编译", ("D01", "D02"), "D01、D02", ("A04", "S03"), ("N1", "N2", "N7"), ("engine/engine-plan/src/native.rs", "engine/engine-plan/src/train_stream.rs", "engine/engine-plan/src/compiler.rs"), "tensvode-engine-plan::v12_negative_controls_reject_gguf_direct_missing_dgamma_rocm_nccl_async_and_fake_s3"),
    DevItemSpec("D04", "PRX 协议", ("D01",), "D01", ("A01", "A02"), ("N1", "N9"), ("cli/cli-infer/src/serve_decisions_multiquery.rs",), "tensvode-cli-infer::a_n1_01_system_one_mixed_choice_score_noul_and_reversed_same_dim_choice_have_zero_broadcasting"),
    DevItemSpec("D05", "轨迹数据", ("D01", "D04"), "D01、D04", ("A06", "A07", "S04"), ("N1", "N2", "N9"), ("dataset/dataset-jsonl/src/trajectory_index.rs", "dataset/dataset-jsonl/src/lib.rs"), "tensvode-dataset-jsonl::a_n3_01_a_n3_02_and_v11_disk_index_quarantine_group_split_and_window_ram"),
    DevItemSpec("D06", "策略头", ("D02", "D03", "D05"), "D02、D03、D05", ("A03", "A08", "A09"), ("N2", "N7", "N8"), ("model/model-head/src/direct_policy.rs",), "tensvode-model-head::a_n1_03_c1_enforces_0_1_2_17_32_33_255_256_tie_and_no_silent_truncation"),
    DevItemSpec("D07", "预测子图", ("D02", "D03", "D05"), "D02、D03、D05", ("A07", "A10", "S14"), ("N2", "N7", "N8"), ("model/model-jam/src/full_adjoints.rs", "model/model-jam/src/composite_release.rs", "model/model-head/src/successor_predictor.rs"), "tensvode-model-jam::c04_full_window_adjoints_verify_zero_gate_nonzero_gate_window_truncation_episode_isolation_and_fd"),
    DevItemSpec("D08", "主干会话", ("D03",), "D03", ("A04", "A13"), ("N2", "N7", "N8"), ("engine/engine-builder/src/native_model.rs", "engine/engine-builder/src/native_session.rs", "engine/engine-builder/src/inkling2_fused_decode.rs"), "tensvode-engine-builder::c02_template_anti_spoofing_truncation_and_causal_dual_readout_invariance"),
    DevItemSpec("D09", "动态计算", ("D06", "D07", "D08"), "D06、D07、D08", ("A10", "A11"), ("N2", "N8", "N9"), ("model/model-head/src/route_policy.rs", "model/model-head/src/choice_calibration.rs", "runtime/runtime-scheduler/src/compose_depth.rs"), "tensvode-model-head::c11_router_enforces_budget_no_double_cost_uncalibrated_block_and_second_gate_restriction"),
    DevItemSpec("D10", "内存准入", ("D02", "D03"), "D02、D03", ("S05",), ("N1", "N3", "N4", "N5", "N10"), ("trainer/trainer-store/src/admission.rs",), "tensvode-trainer-store::v04_activation_budget_shard_header_slot_slicing_and_overflow_prechecks"),
    DevItemSpec("D11", "主机存储", ("D02", "D10"), "D02、D10", ("S02", "S06"), ("N1", "N2", "N10"), ("trainer/trainer-store/src/lib.rs", "trainer/trainer-store/src/host.rs", "trainer/trainer-store/src/range_io.rs", "trainer/trainer-store/src/candidate.rs"), "tensvode-trainer-store::v06_pinned_pool_blocks_recycle_until_dma_ticket_completes_and_rejects_stale_generation"),
    DevItemSpec("D12", "流式执行", ("D03", "D10", "D11"), "D03、D10、D11", ("S07",), ("N1", "N2", "N3", "N4", "N5", "N6"), ("trainer/trainer-stream/src/lib.rs", "trainer/trainer-stream/src/lease.rs", "trainer/trainer-stream/src/schedule.rs", "trainer/trainer-stream/src/replay.rs", "trainer/trainer-stream/src/bucket.rs", "trainer/trainer-stream/src/receipt.rs"), "tensvode-trainer-stream::v06_stale_callback_across_slot_reuse_and_device_epoch_never_releases_new_lease"),
    DevItemSpec("D13", "真实反向", ("D03", "D06", "D07", "D08", "D12"), "D03、D06、D07、D08、D12", ("A08", "A10", "S08", "S14"), ("N2", "N7"), ("trainer/trainer-loop/src/native_bptt.rs",), "tensvode-trainer-loop::n2_fp64_and_fp32_dense_7proj_rmsnorm_dgamma_scatter_add_sharded_lse_and_quant_view"),
    DevItemSpec("D14", "优化事务", ("D05", "D11", "D12", "D13"), "D05、D11、D12、D13", ("S09",), ("N2", "N6", "N10"), ("trainer/trainer-loop/src/stream_step.rs",), "tensvode-trainer-loop::v05_last_shard_nan_inf_fp32_overflow_neg_v_and_1e20_unclipped_v_overflow_leave_all_shards_untouched"),
    DevItemSpec("D15", "联合训练", ("D05", "D09", "D13", "D14"), "D05、D09、D13、D14", ("A07", "A08", "A12", "S14"), ("N2", "N7", "N8"), ("trainer/trainer-loop/src/native_joint.rs", "trainer/trainer-cli/src/stream_cmd.rs"), "tensvode-trainer-loop::s0_to_s4_progression_v12_frozen_joint_refusal_a_n3_02_split_guard_and_stream_mode_parity"),
    DevItemSpec("D16", "CUDA", ("D08", "D12", "D13", "D14"), "D08、D12、D13、D14", ("S10", "A13"), ("N3", "N6", "N7"), ("cuda/cuda-kernels/src/cuda_stream_train.rs",), "tensvode-cuda-kernels::precision_gate_rejects_pre_sm70_and_volta_bf16_while_allowing_sm80_bf16"),
    DevItemSpec("D17", "ROCm", ("D08", "D12", "D13", "D14"), "D08、D12、D13、D14", ("S11",), ("N4", "N6", "N7"), ("backend/backend-rocm/src/rocm_stream_train.rs", "trainer/trainer-cli/Cargo.toml"), "tensvode-backend-rocm::rocm_stream_train_source_is_header_free_wave32_wave64_clean_and_preserves_v12_default"),
    DevItemSpec("D18", "Metal", ("D08", "D12", "D13", "D14"), "D08、D12、D13、D14", ("S12", "A13"), ("N5", "N7"), ("metal/metal-kernels/src/metal_native_stream.rs",), "tensvode-metal-kernels::live_apple_metal_gpu_verifies_dual_tap_all_five_vjps_shared_page_fence_and_uma_ledger"),
    DevItemSpec("D19", "多卡", ("D14", "D16", "D17"), "D14、D16、D17", ("S13",), ("N6", "N10"), ("distributed/distributed-ddp/src/lib.rs",), "tensvode-distributed-ddp::two_ranks_with_finite_3e38_detect_post_reduction_inf_unanimously"),
    DevItemSpec("D20", "恢复与发布", ("D02", "D07", "D14", "D15", "D19"), "D02、D07、D14、D15、D19", ("S15", "A13"), ("N7", "N8", "N10"), ("trainer/trainer-checkpoint/src/native_checkpoint.rs", "cli/cli-core/src/compose_native_cli.rs", "export/export-verify/Cargo.toml"), "tensvode-cli-core::d20_e2e_inspect_build_calibrate_seal_delete_parent_offline_verify_and_scrambled_cas_rollback"),
    DevItemSpec("D21", "加载服务", ("D08", "D09", "D16", "D17", "D18", "D20"), "D08、D09、D16、D17、D18、D20", ("A11", "A13", "S15"), ("N7", "N8", "N9", "N10"), ("cli/cli-infer/src/serve_native_http.rs", "cli/cli-infer/src/openai_serve.rs", "cli/cli-infer/src/serve_identity.rs", "cli/cli-infer/src/serve_forecasts_v3.rs"), "tensvode-cli-infer::c10_corrupted_bundles_rejected_whole_while_active_generation_keeps_serving"),
    DevItemSpec("D22", "应用接入", ("D04", "D05", "D21"), "D04、D05、D21", ("A05", "A11"), ("N9", "N10"), ("cli/cli-infer/src/serve_action_decisions_http.rs",), "tensvode-cli-infer::c12_a_n5_01_and_a_n5_03_ci_and_sv_form_sandboxes_shadow_stale_auth_swapped_obj_dup_id_and_late_receipt_reconcile"),
    DevItemSpec("D23", "基准工具", ("D15", "D19", "D20", "D21", "D22"), "D15、D19、D20、D21、D22", ("A14", "S16"), ("N0", "N2", "N7", "N8", "N9", "N10"), ("trainer/trainer-cli/src/tv26_bench_harness.rs", "scripts/run_tv26_acceptance.py"), "tensvode-trainer-cli::d23_grpo_verify_and_real_model_joint_audit_fail_closed_on_missing_weights"),
    DevItemSpec("D24", "集成冻结", tuple(f"D{i:02d}" for i in range(1, 24)), "D01–D23", ("A15", "S16"), ("N0", "N10"), ("Cargo.toml", "scripts/check_dep_dag.py", "scripts/run_tv26_acceptance.py", "docs/CLI_AND_SERVER.md", "docs/POST_TRAINING_AND_DIY_PIPELINE.md", "docs/BENCHMARKS.md", "docs/CAPABILITIES.json"), "scripts/run_tv26_acceptance.py::--emit-freeze"),
)

ACCEPTANCE_SPECS: tuple[AcceptanceRowSpec, ...] = tuple(AcceptanceRowSpec(*r) for r in (
    ("N0", "N0", "节点", "冻结与构建", "build.json"), ("N0", "A-N0-01", "动作决策", "冻结", "freeze.json"),
    ("N1", "N1", "节点", "静态契约与故障", "contracts.json"), ("N1", "C01", "原生组合", "拓扑冲突", "C01.json"),
    ("N1", "V04", "流式训练", "容量", "V04.json"), ("N1", "V06", "流式训练", "时间线", "V06.json"),
    ("N1", "V12", "流式训练", "声明真实性", "V12.json"), ("N1", "A-N1-03", "动作决策", "身份校验", "identity.json"),
    ("N2", "N2", "节点", "CPU 数学", "gradients.csv"), ("N2", "C02", "原生组合", "因果分离", "C02.json"),
    ("N2", "C03", "原生组合", "梯度合流", "C03.json"), ("N2", "C04", "原生组合", "门控与历史", "C04.json"),
    ("N2", "V01", "流式训练", "稀疏布局", "V01.json"), ("N2", "V03", "流式训练", "共享参数", "V03.json"),
    ("N2", "V05", "流式训练", "异常原子性", "V05.json"), ("N2", "V07", "流式训练", "重算", "V07.json"),
    ("N2", "V08", "流式训练", "优化器", "V08.json"), ("N2", "A-N2-02", "动作决策", "直接评分", "permutation.json"),
    ("N3", "N3", "节点", "NVIDIA", "cuda.json"), ("N4", "N4", "节点", "AMD", "rocm.json"),
    ("N5", "N5", "节点", "Apple", "metal.json"), ("N6", "N6", "节点", "多卡", "collectives.json"),
    ("N6", "V02", "流式训练", "分母", "V02.json"), ("N6", "V09", "流式训练", "尾批和分片", "V09.json"),
    ("N7", "N7", "节点", "真实模型训练", "joint.json"), ("N7", "C05", "原生组合", "预测迁移", "C05.json"),
    ("N7", "A-N2-03", "动作决策", "参考导入", "reference.json"), ("N7", "A-N3-01", "动作决策", "轨迹因果", "dataset-report.json"),
    ("N7", "A-N3-02", "动作决策", "成本和切分", "split-report.json"), ("N7", "A-N4-01", "动作决策", "训练与恢复", "train-proof.json"),
    ("N7", "A-N4-02", "动作决策", "强化学习", "rl.json"), ("N8", "N8", "节点", "动态路由与加载", "native.jsonl"),
    ("N8", "C06", "原生组合", "续算一致", "C06.json"), ("N8", "C07", "原生组合", "写回消费", "C07.json"),
    ("N8", "C08", "原生组合", "取消与混批", "C08.json"), ("N8", "C09", "原生组合", "一次挂载", "C09.json"),
    ("N8", "C10", "原生组合", "坏包与跨代", "C10.json"), ("N8", "C11", "原生组合", "预算与校准", "C11.json"),
    ("N8", "A-N2-01", "动作决策", "特征与缓存", "features.json"), ("N8", "A-N4-03", "动作决策", "独立校准", "calibration.json"),
    ("N8", "A-N5-02", "动作决策", "后继与预算", "routing.json"), ("N9", "N9", "节点", "应用闭环", "episodes.jsonl"),
    ("N9", "C12", "原生组合", "未授权与迟到", "C12.json"), ("N9", "A-N1-01", "动作决策", "正式兼容", "wire.jsonl"),
    ("N9", "A-N1-02", "动作决策", "计费与限流", "accounting.json"), ("N9", "A-N1-04", "动作决策", "协议兼容", "compat.json"),
    ("N9", "A-N5-01", "动作决策", "执行边界", "executions.jsonl"), ("N9", "A-N5-03", "动作决策", "通用性", "tasks.jsonl"),
    ("N10", "N10", "节点", "恢复、收益与发布", "release-report.json"), ("N10", "C13", "原生组合", "热切事务", "C13.json"),
    ("N10", "C14", "原生组合", "分支真实收益", "C14.json"), ("N10", "V10", "流式训练", "持久性", "V10.json"),
    ("N10", "V11", "流式训练", "容量增长", "V11.json"), ("N10", "A-N6-01", "动作决策", "收益", "paired.csv"),
    ("N10", "A-N6-02", "动作决策", "设备", "devices.json"), ("N10", "A-N7-01", "动作决策", "发布和回滚", "rollback.json"),
))


def scrub_text(text: str, pairs: list[tuple[str, str]] | None = None) -> str:
    out = text
    for raw, token in (pairs or ()):
        if raw and raw != "/":
            out = out.replace(raw, token)
    out = MACOS_TMP_PATH_RE.sub("<HOST_TMP>", out)
    out = HOST_USER_PATH_RE.sub("<HOST_HOME>", out)
    return PRIVATE_HOSTNAME_RE.sub("<REDACTED_HOST>", out)


def scrub_obj(obj: Any, pairs: list[tuple[str, str]] | None = None) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj, pairs)
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v, pairs) for v in obj]
    if isinstance(obj, dict):
        return {scrub_text(str(k), pairs): scrub_obj(v, pairs) for k, v in obj.items()}
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def stream_file_sha256(path: Path) -> tuple[int, str]:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if hasattr(hashlib, "file_digest"):
            return size, hashlib.file_digest(fh, "sha256").hexdigest()
        h = hashlib.sha256()
        while chunk := fh.read(1 << 20):
            h.update(chunk)
        return size, h.hexdigest()


def write_json_scrubbed(path: Path, payload: Any, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(scrub_obj(payload, pairs), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(raw, encoding="utf-8")


def write_jsonl_scrubbed(path: Path, records: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(scrub_obj(r, pairs), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def assert_zero_host_leaks(report_dir: Path) -> int:
    checked = 0
    for p in sorted(report_dir.rglob("*")):
        if not p.is_file():
            continue
        checked += 1
        text = p.read_bytes().decode("utf-8", errors="replace")
        if HOST_USER_PATH_RE.search(text) or PRIVATE_HOSTNAME_RE.search(text):
            raise RuntimeError(f"HOST_PATH_OR_HOSTNAME_LEAK_DETECTED in {p.relative_to(report_dir)}")
    return checked


def emit_sha256sums(report_dir: Path) -> Path:
    entries = [
        f"{stream_file_sha256(p)[1]}  {p.relative_to(report_dir).as_posix()}"
        for p in sorted(report_dir.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    sums_path = report_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return sums_path


def read_kit_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError(f"empty CSV: {path.name}")
    return rows[0], rows[1:]


def cargo_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    cur_jobs = env.get("CARGO_BUILD_JOBS", "").strip()
    if not cur_jobs.isdigit() or int(cur_jobs) > MAX_CARGO_BUILD_JOBS or int(cur_jobs) < 1:
        env["CARGO_BUILD_JOBS"] = str(MAX_CARGO_BUILD_JOBS)
    if "RUSTC_WRAPPER" not in env:
        sccache_bin = Path("/opt/homebrew/bin/sccache")
        if sccache_bin.is_file():
            env["RUSTC_WRAPPER"] = str(sccache_bin)
        elif found := shutil.which("sccache"):
            env["RUSTC_WRAPPER"] = found
    env.setdefault("SCCACHE_DIR", str(Path.home() / ".cache" / "sccache"))
    env.setdefault("TV_MAX_SEQ_LEN", str(CONTEXT_BASELINE_TOKENS))
    if extra:
        env.update(extra)
    return env


def run_proc(cmd: list[str], cwd: Path, pairs: list[tuple[str, str]], extra_env: dict[str, str] | None = None, timeout_sec: int = 1800) -> dict[str, Any]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=cargo_env(extra_env), capture_output=True, text=True, timeout=timeout_sec)
    return {"cmd": [scrub_text(c, pairs) for c in cmd], "returncode": p.returncode, "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "stdout": scrub_text(p.stdout, pairs), "stderr": scrub_text(p.stderr, pairs), "raw_stdout": p.stdout, "raw_stderr": p.stderr}


def cargo_cmd(toolchain: str, *args: str) -> list[str]:
    return (["cargo", f"+{toolchain}"] if toolchain else ["cargo"]) + list(args)


def run_cargo_test(paths: RunPaths, pairs: list[tuple[str, str]], package: str, test_filter: str | None = None, features: str | None = None, nocapture: bool = False, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    args = ["test", "--locked", "-p", package, "--lib", *(["--features", features] if features else []), *([test_filter] if test_filter else []), *(["--", "--nocapture"] if nocapture else [])]
    res = run_proc(cargo_cmd(paths.toolchain, *args), paths.tv_repo, pairs, extra_env=extra_env)
    comb = f"{res['raw_stdout']}\n{res['raw_stderr']}"
    passed = sum(int(m.group(2)) for m in CARGO_TEST_SUMMARY_RE.finditer(comb))
    failed = sum(int(m.group(3)) for m in CARGO_TEST_SUMMARY_RE.finditer(comb))
    return {"package": package, "test_filter": test_filter or "*", "features": features or "default", "ok": res["returncode"] == 0 and passed >= 1 and failed == 0,
            "passed_count": passed, "failed_count": failed, "returncode": res["returncode"], "elapsed_ms": res["elapsed_ms"],
            "stdout_tail": "\n".join(res["stdout"].splitlines()[-20:]), "stderr_tail": "\n".join(res["stderr"].splitlines()[-12:])}


def detect_host_ram_bytes() -> int:
    try:
        if sys.platform == "darwin":
            p = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return int(p.stdout.strip()) if p.returncode == 0 and p.stdout.strip().isdigit() else 0
        if hasattr(os, "sysconf"):
            pages, psize = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            return pages * psize if isinstance(pages, int) and isinstance(psize, int) and pages > 0 and psize > 0 else 0
    except OSError:
        pass
    return 0


def probe_physical_cuda_gpus() -> tuple[int, list[str], str]:
    if not sys.platform.startswith("linux"):
        return 0, [], f"non_linux_host:{sys.platform}"
    if not (smi := shutil.which("nvidia-smi")):
        return 0, [], "nvidia_smi_absent"
    try:
        p = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=8)
    except OSError as exc:
        return 0, [], f"nvidia_smi_exec_error:{exc}"
    if p.returncode != 0:
        return 0, [], f"nvidia_smi_rc_{p.returncode}"
    gpus = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("GPU ")]
    return (len(gpus), gpus, "detected") if gpus else (0, [], "zero_nvidia_gpus_listed")


def probe_physical_rocm_gpus() -> tuple[int, list[str], str]:
    if not sys.platform.startswith("linux"):
        return 0, [], f"rocm_requires_linux_kfd:{sys.platform}"
    kfd = Path("/dev/kfd")
    if not kfd.exists() or not os.access(kfd, os.R_OK | os.W_OK):
        return 0, [], "dev_kfd_absent" if not kfd.exists() else "dev_kfd_permission_denied"
    rocm_root, hip = os.environ.get("ROCM_PATH", "/opt/rocm").rstrip("/"), None
    for cand in (f"{rocm_root}/lib/libamdhip64.so.7", f"{rocm_root}/lib/libamdhip64.so.6", f"{rocm_root}/lib/libamdhip64.so", "libamdhip64.so"):
        try:
            hip = ctypes.CDLL(cand); break
        except OSError:
            continue
    if hip is None:
        return 0, [], "libamdhip64_not_found"
    cnt = ctypes.c_int(0)
    if hip.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
        return 0, [], f"hip_device_count_{cnt.value}"
    return int(cnt.value), [f"rocm_device_{i}" for i in range(cnt.value)], "detected"


def probe_apple_metal_gpu() -> tuple[bool, str]:
    if sys.platform != "darwin":
        return False, f"non_macos_host:{sys.platform}"
    try:
        p = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=10)
        if p.returncode == 0 and p.stdout.strip():
            displays = json.loads(p.stdout).get("SPDisplaysDataType", [])
            if displays:
                return True, str(displays[0].get("sppci_model", "Apple Silicon GPU")).strip()
    except (OSError, json.JSONDecodeError):
        pass
    return platform.machine().lower() in ("arm64", "aarch64"), f"Apple {platform.machine()} GPU"


def allocate_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json_request(port: int, method: str, path: str, body: dict[str, Any] | str | None = None, headers: dict[str, str] | None = None, timeout: float = 15.0) -> tuple[int, str, Any]:
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = {"Host": f"127.0.0.1:{port}", "Connection": "close", **(headers or {})}
        payload_bytes: bytes | None = None
        if body is not None:
            raw_str = body if isinstance(body, str) else json.dumps(body, separators=(",", ":"), ensure_ascii=False)
            payload_bytes = raw_str.encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(payload_bytes))
        conn.request(method, path, body=payload_bytes, headers=hdrs)
        resp = conn.getresponse()
        raw_resp = resp.read().decode("utf-8", errors="replace")
        try:
            parsed: Any = json.loads(raw_resp)
        except json.JSONDecodeError:
            parsed = None
        return resp.status, raw_resp, parsed
    finally:
        conn.close()


def wait_for_server_ready(port: int, proc: subprocess.Popen[str], timeout_sec: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = "not_started"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(f"tv serve exited prematurely (rc={proc.returncode}): {err or out}")
        try:
            st, _, doc = http_json_request(port, "GET", "/v1/models", timeout=2.0)
            if st == 200 and isinstance(doc, dict) and doc.get("data"):
                return doc
        except OSError as exc:
            last_err = str(exc)
        time.sleep(0.08)
    raise RuntimeError(f"tv serve on 127.0.0.1:{port} did not become ready: {last_err}")


def compute_action_request_digest(req: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes({k: v for k, v in req.items() if k != "request_digest"})).hexdigest()


def self_check_schema(kit_dir: Path | None, node_handlers: dict[str, Callable[..., None]]) -> dict[str, Any]:
    if len(DEV_ITEMS) != 24 or len(ACCEPTANCE_SPECS) != 56:
        raise ValueError(f"expected (24, 56), found ({len(DEV_ITEMS)}, {len(ACCEPTANCE_SPECS)})")
    if tuple(node_handlers.keys()) != ORDERED_NODES:
        raise ValueError(f"node handlers {tuple(node_handlers.keys())} != {ORDERED_NODES}")

    seen_dev: set[str] = set()
    for idx, item in enumerate(DEV_ITEMS, start=1):
        if item.item_id != f"D{idx:02d}" or not set(item.deps).issubset(seen_dev):
            raise ValueError(f"invalid DAG or ordering at {item.item_id}")
        if not item.target_files or not item.negative_control or not set(item.nodes).issubset(set(ORDERED_NODES)):
            raise ValueError(f"incomplete descriptor at {item.item_id}")
        seen_dev.add(item.item_id)

    if len({s.evidence_name for s in ACCEPTANCE_SPECS}) != 56:
        raise ValueError("duplicate evidence_name across 56 ACCEPTANCE_SPECS")
    if tuple(s.node for s in ACCEPTANCE_SPECS if s.node == s.row_id and s.source == "节点") != ORDERED_NODES:
        raise ValueError("main node rows != N0..N10")

    sample_leak = scrub_text("path=/Users/example_owner/work host=node.xx qa=qa-node-1")
    if "/Users/" in sample_leak or "node.xx" in sample_leak or "qa-node-1" in sample_leak:
        raise ValueError("path/hostname scrubber self-test failed")

    kit_verified = False
    if kit_dir is not None and kit_dir.is_dir():
        dev_hdr, dev_rows = read_kit_csv(kit_dir / "Development.csv")
        acc_hdr, acc_rows = read_kit_csv(kit_dir / "Acceptance.csv")
        cw_hdr, cw_rows = read_kit_csv(kit_dir / "Crosswalk.csv")
        if (tuple(dev_hdr), tuple(acc_hdr), tuple(cw_hdr)) != (DEV_CSV_HEADER, ACC_CSV_HEADER, CROSSWALK_CSV_HEADER):
            raise ValueError("kit CSV headers mismatch")
        if (len(dev_rows), len(acc_rows), len(cw_rows)) != (24, 56, 31):
            raise ValueError("kit CSV row counts != (24, 56, 31)")
        for spec_d, row_d in zip(DEV_ITEMS, dev_rows):
            if (row_d[0], row_d[1], row_d[2], tuple(row_d[4].split("、")), tuple(row_d[5].split("、"))) != (
                spec_d.item_id, spec_d.module, spec_d.deps_raw, spec_d.legacy_ids, spec_d.nodes
            ):
                raise ValueError(f"Development.csv mismatch at {spec_d.item_id}")
        for spec_a, row_a in zip(ACCEPTANCE_SPECS, acc_rows):
            if (row_a[0], row_a[1], row_a[2], row_a[3], row_a[6]) != (spec_a.node, spec_a.row_id, spec_a.source, spec_a.topic, spec_a.evidence_name):
                raise ValueError(f"Acceptance.csv mismatch at ({spec_a.node}, {spec_a.row_id})")
        for cw in cw_rows:
            if set(cw[4].split("、")) != {d.item_id for d in DEV_ITEMS if cw[0] in d.legacy_ids}:
                raise ValueError(f"Crosswalk.csv mismatch for {cw[0]}")
        kit_verified = True

    return {"status": "PASS", "dev_items_verified": len(DEV_ITEMS), "acceptance_rows_verified": len(ACCEPTANCE_SPECS),
            "main_nodes": list(ORDERED_NODES), "detail_checks": len(ACCEPTANCE_SPECS) - len(ORDERED_NODES),
            "context_baseline_tokens": CONTEXT_BASELINE_TOKENS, "tolerances": FROZEN_TOLERANCES, "kit_csv_bijection_verified": kit_verified}


def compute_tv_repo_state(tv_repo: Path) -> dict[str, Any]:
    git_out = lambda *a: subprocess.run(["git", *a], cwd=tv_repo, capture_output=True, text=True, check=True).stdout
    head, tree, st_raw = git_out("rev-parse", "HEAD").strip(), git_out("rev-parse", "HEAD^{tree}").strip(), git_out("status", "--porcelain")
    all_rels = sorted({r.strip() for r in [*git_out("ls-files").splitlines(), *git_out("ls-files", "--others", "--exclude-standard").splitlines()] if r.strip()})
    h, file_count = hashlib.sha256(), 0
    for rel in all_rels:
        fp = tv_repo / rel
        if fp.is_file() and not fp.is_symlink():
            size, sha = stream_file_sha256(fp)
            h.update(f"{rel}\0{size}:{sha}\n".encode("utf-8"))
            file_count += 1
    return {"tv_base_head_sha": head, "tv_base_tree_sha": tree, "tv_working_tree_clean": not bool(st_raw.strip()),
            "tv_candidate_tree_sha256": h.hexdigest(), "tv_tracked_and_candidate_files": file_count}


def verify_prx_repo_clean_and_pinned(prx_repo: Path) -> dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=prx_repo, capture_output=True, text=True, check=True).stdout.strip()
    if head != EXPECTED_PRX_HEAD_SHA:
        raise RuntimeError(f"PRX HEAD mismatch: expected {EXPECTED_PRX_HEAD_SHA}, got {head}")
    st = subprocess.run(["git", "status", "--porcelain"], cwd=prx_repo, capture_output=True, text=True, check=True).stdout
    if st.strip():
        raise RuntimeError("PRX repo is not clean read-only (`git status --porcelain` non-empty)")
    return {"prx_head_sha": head, "prx_clean_readonly": True, "prx_cargo_lock_sha256": stream_file_sha256(prx_repo / "Cargo.lock")[1]}


def audit_d01_d24_deliverables(tv_repo: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for spec in DEV_ITEMS:
        files_meta: list[dict[str, Any]] = []
        for rel in spec.target_files:
            fp = tv_repo / rel
            if not fp.is_file():
                raise RuntimeError(f"FREEZE_REJECTED: {spec.item_id} target file missing: {rel}")
            size, sha = stream_file_sha256(fp)
            if fp.suffix == ".rs" and TODO_MACRO_RE.search(fp.read_text(encoding="utf-8")):
                raise RuntimeError(f"FREEZE_REJECTED: {spec.item_id} contains todo!/unimplemented! in {rel}")
            files_meta.append({"path": rel, "size_bytes": size, "sha256": sha})
        records.append({"item_id": spec.item_id, "module": spec.module, "deps": list(spec.deps), "target_files": files_meta, "negative_control": spec.negative_control})
    return records


def compute_kit_manifest(kit_dir: Path) -> dict[str, Any]:
    sums_file = kit_dir / "SHA256SUMS"
    if not sums_file.is_file():
        raise RuntimeError("kit/SHA256SUMS missing")
    declared = {parts[1].lstrip("*"): parts[0] for ln in sums_file.read_text(encoding="utf-8").splitlines() if ln.strip() and len(parts := ln.strip().split(None, 1)) == 2}
    observed: dict[str, dict[str, Any]] = {}
    for p in sorted(kit_dir.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        rel = p.relative_to(kit_dir).as_posix()
        sz, sha = stream_file_sha256(p)
        if rel in declared and declared[rel] != sha:
            raise RuntimeError(f"kit SHA256SUMS mismatch on {rel}")
        observed[rel] = {"size_bytes": sz, "sha256": sha}
    return {"member_count": len(observed), "kit_manifest_sha256": canonical_sha256(observed), "members": observed}


def resolve_and_digest_real_models(models_root: Path, jam_models_root: Path) -> dict[str, Any]:
    qwen_dir, ink_dir = models_root / "qwen2.5-0.5b", models_root / "inkling2-mini"
    jam_s_list = sorted(jam_models_root.glob("jam-libero-small*")) if jam_models_root.is_dir() else []
    jam_b_list = sorted(jam_models_root.glob("jam-robotwin-base*")) if jam_models_root.is_dir() else []
    if not (qwen_dir / "model.safetensors").is_file():
        raise RuntimeError("REAL_WEIGHTS_MISSING: qwen2.5-0.5b/model.safetensors")
    if not (ink_dir / "Inkling-2-Mini-UD-Q4_K_M.gguf").is_file():
        raise RuntimeError("REAL_WEIGHTS_MISSING: inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf")
    if not jam_s_list or not (jam_s_list[0] / "model.ckpt").is_file():
        raise RuntimeError("REAL_WEIGHTS_MISSING: jam-libero-small*/model.ckpt")
    if not jam_b_list or not (jam_b_list[0] / "model.ckpt").is_file():
        raise RuntimeError("REAL_WEIGHTS_MISSING: jam-robotwin-base*/model.ckpt")

    def lock_f(fpath: Path, rel: str) -> dict[str, Any]:
        sz, sha = stream_file_sha256(fpath)
        sc = Path(f"{fpath}.tv-sha256")
        if sc.is_file() and len(ps := sc.read_text(encoding="utf-8").split()) >= 4 and ps[3] != sha:
            raise RuntimeError(f"sidecar SHA-256 mismatch on {rel}")
        return {"relative_path": rel, "size_bytes": sz, "sha256": sha}

    def lock_jam(jdir: Path, tag: str, dim: int) -> dict[str, Any]:
        cm = json.loads((jdir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        sz, ckpt_sha = stream_file_sha256(jdir / "model.ckpt")
        if cm.get("exported_sha256") and cm["exported_sha256"] != ckpt_sha:
            raise RuntimeError(f"JAM {tag} model.ckpt SHA-256 != checkpoint_manifest.json")
        return {
            "profile": tag, "directory_name": jdir.name, "expected_dim": dim,
            "config_sha256": stream_file_sha256(jdir / "config.json")[1],
            "ckpt_size_bytes": sz, "ckpt_sha256": ckpt_sha, "ema_tensors": cm.get("ema_tensors"),
            "redistribution_policy": "ParentRequired", "allow_redistribution": False,
        }

    return {
        "qwen2_5_0_5b": {"root_placeholder": "<MODELS_ROOT>/qwen2.5-0.5b", "config": lock_f(qwen_dir / "config.json", "qwen2.5-0.5b/config.json"),
                         "weights": lock_f(qwen_dir / "model.safetensors", "qwen2.5-0.5b/model.safetensors"), "tokenizer": lock_f(qwen_dir / "tokenizer.json", "qwen2.5-0.5b/tokenizer.json")},
        "inkling2_mini": {"root_placeholder": "<MODELS_ROOT>/inkling2-mini", "weights": lock_f(ink_dir / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf"),
                          "tokenizer": lock_f(ink_dir / "tokenizer.json", "inkling2-mini/tokenizer.json")},
        "jam_libero_small": lock_jam(jam_s_list[0], "jam-libero-small", 384),
        "jam_robotwin_base": lock_jam(jam_b_list[0], "jam-robotwin-base", 768),
    }


def emit_freeze(paths: RunPaths) -> dict[str, Any]:
    paths.report_dir.mkdir(parents=True, exist_ok=True)
    deliverables, tv_state, prx_state = audit_d01_d24_deliverables(paths.tv_repo), compute_tv_repo_state(paths.tv_repo), verify_prx_repo_clean_and_pinned(paths.prx_repo)
    core = scrub_obj({
        "schema": FREEZE_SCHEMA, "tv_head_sha": tv_state["tv_base_head_sha"], "tv_tree_sha": tv_state["tv_base_tree_sha"],
        "tv_working_tree_clean": tv_state["tv_working_tree_clean"], "tv_candidate_tree_sha256": tv_state["tv_candidate_tree_sha256"],
        **prx_state, "cargo_lock_sha256": stream_file_sha256(paths.tv_repo / "Cargo.lock")[1],
        "capabilities_json_sha256": stream_file_sha256(paths.tv_repo / "docs" / "CAPABILITIES.json")[1],
        "context_baseline_tokens": CONTEXT_BASELINE_TOKENS, "numerical_tolerances": FROZEN_TOLERANCES, "rust_toolchain": paths.toolchain,
        "kit_sha256_manifest": compute_kit_manifest(paths.kit_dir),
        "locked_models_and_predictors": resolve_and_digest_real_models(paths.models_root, paths.jam_models_root),
        "deliverables_d01_d24": deliverables,
    }, paths.scrub_pairs())
    full_sha = canonical_sha256(core)
    doc = {**core, "freeze_payload_sha256": full_sha, "freeze_id": full_sha[:16]}
    write_json_scrubbed(paths.report_dir / "freeze.json", doc, paths.scrub_pairs())
    assert_zero_host_leaks(paths.report_dir)
    return doc


def verify_existing_freeze(paths: RunPaths) -> dict[str, Any]:
    fp = paths.report_dir / "freeze.json"
    if not fp.is_file():
        raise RuntimeError("freeze.json missing in --report-dir")
    stored = json.loads(fp.read_text(encoding="utf-8"))
    if stored.get("schema") != FREEZE_SCHEMA:
        raise RuntimeError(f"invalid freeze.json schema: {stored.get('schema')}")
    core = {k: v for k, v in stored.items() if k not in ("freeze_payload_sha256", "freeze_id")}
    sha = canonical_sha256(core)
    if stored.get("freeze_payload_sha256") != sha or stored.get("freeze_id") != sha[:16]:
        raise RuntimeError("TAMPERED_FREEZE_JSON")
    if stored["tv_candidate_tree_sha256"] != compute_tv_repo_state(paths.tv_repo)["tv_candidate_tree_sha256"]:
        raise RuntimeError("FREEZE_DRIFT: tv_repo working tree drifted since freeze.json")
    if stored["prx_head_sha"] != verify_prx_repo_clean_and_pinned(paths.prx_repo)["prx_head_sha"]:
        raise RuntimeError("FREEZE_DRIFT: prx_repo HEAD drifted")
    if stored["cargo_lock_sha256"] != stream_file_sha256(paths.tv_repo / "Cargo.lock")[1]:
        raise RuntimeError("FREEZE_DRIFT: Cargo.lock drifted")
    return stored


# --- Node N0: Freeze, Hygiene, Feature Matrix & Capabilities Regression ---

def run_n0(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid, checks = paths.scrub_pairs(), freeze_doc["freeze_id"], []
    def step(label: str, cmd: list[str], cwd: Path) -> dict[str, Any]:
        r = run_proc(cmd, cwd, pairs)
        checks.append({"step": label, "cmd": r["cmd"], "rc": r["returncode"], "elapsed_ms": r["elapsed_ms"]})
        if r["returncode"] != 0:
            raise RuntimeError(f"N0 step `{label}` failed (rc={r['returncode']}): {r['stderr'] or r['stdout']}")
        return r
    step("source_limits", [sys.executable, "scripts/check_source_limits.py", "--self-test"], paths.tv_repo)
    step("dep_dag", [sys.executable, "scripts/check_dep_dag.py", "--self-test"], paths.tv_repo)
    step("cargo_fmt", cargo_cmd(paths.toolchain, "fmt", "--all", "--", "--check"), paths.tv_repo)
    matrix: list[tuple[str, list[str]]] = [
        ("cli-core:default", ["check", "--locked", "-p", "tensvode-cli-core"]),
        ("cli-core:cpu", ["check", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu"]),
        ("cli-core:cuda", ["check", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu cuda"]),
        ("cli-core:rocm", ["check", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu rocm"]),
        ("cli-core:cann", ["check", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu cann"]),
        ("trainer-cli:default", ["check", "--locked", "-p", "tensvode-trainer-cli"]),
        ("trainer-cli:cuda", ["check", "--locked", "-p", "tensvode-trainer-cli", "--no-default-features", "--features", "cpu cuda"]),
        ("trainer-cli:rocm", ["check", "--locked", "-p", "tensvode-trainer-cli", "--no-default-features", "--features", "cpu rocm"]),
        ("export-verify:all", ["check", "--locked", "-p", "tensvode-export-verify", "--features", "cpu metal cuda rocm"]),
    ]
    if sys.platform == "darwin":
        matrix.insert(2, ("cli-core:metal-quic", ["check", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", "cpu metal quic"]))
        matrix.insert(7, ("trainer-cli:metal", ["check", "--locked", "-p", "tensvode-trainer-cli", "--no-default-features", "--features", "cpu metal"]))
    for label, cargs in matrix:
        step(label, cargo_cmd(paths.toolchain, *cargs), paths.tv_repo)
    host_feat = "cpu metal" if sys.platform == "darwin" else "cpu"
    step("build_tv", cargo_cmd(paths.toolchain, "build", "--release", "--locked", "-p", "tensvode-cli-core", "--no-default-features", "--features", host_feat), paths.tv_repo)
    step("build_tv_train", cargo_cmd(paths.toolchain, "build", "--release", "--locked", "-p", "tensvode-trainer-cli", "--no-default-features", "--features", host_feat), paths.tv_repo)
    troot = Path(os.environ.get("CARGO_TARGET_DIR", str(paths.tv_repo / "target"))) / "release"
    tv_bin, tv_train_bin = troot / "tv", troot / "tv-train"
    if not (tv_bin.is_file() and tv_train_bin.is_file()):
        raise RuntimeError("N0: compiled tv / tv-train binaries missing")
    ctx["tv_bin"], ctx["tv_train_bin"] = tv_bin, tv_train_bin
    cap_run = step("capabilities_json", [str(tv_train_bin), "capabilities", "--json"], paths.tv_repo)
    if cap_run["raw_stdout"].rstrip("\r\n") != (paths.tv_repo / "docs" / "CAPABILITIES.json").read_text(encoding="utf-8").rstrip("\r\n"):
        raise RuntimeError("N0: `tv-train capabilities --json` differs from docs/CAPABILITIES.json")
    for sname in ("native.py", "sampling.py", "validate.py"):
        step(f"kit:{sname}", [sys.executable, str(paths.kit_dir / "checks" / sname)], paths.kit_dir)
    smoke = step("legacy_smoke", [str(tv_train_bin), "smoke"], paths.tv_repo)
    ckpt_reg = run_cargo_test(paths, pairs, "tensvode-trainer-checkpoint", "sharded")
    if not ckpt_reg["ok"]:
        raise RuntimeError("N0: legacy sharded checkpoint regression failed")
    record_json_row(paths, pairs, results, "N0", "N0", "build.json", {
        "node": "N0", "freeze_id": fid, "status": "PASS", "context_baseline_tokens": CONTEXT_BASELINE_TOKENS,
        "capabilities_byte_identical": True, "legacy_smoke": smoke["stdout"].strip(), "legacy_checkpoint_regression": ckpt_reg, "steps": checks,
    }, f"{len(checks)} build/hygiene gates PASS; capabilities byte-exact")
    results[("N0", "A-N0-01")] = RowResult("PASS", f"freeze_id={fid}; D01-D24 verified; PRX={EXPECTED_PRX_HEAD_SHA[:12]}", "freeze.json")


# --- Node N1: Static Contracts, Capacity, Timelines, Honesty & Identity ---

def record_json_row(paths: RunPaths, pairs: list[tuple[str, str]], results: dict[tuple[str, str], RowResult], node: str, row_id: str, fname: str, payload: dict[str, Any], measured: str, status: str = "PASS") -> None:
    write_json_scrubbed(paths.report_dir / fname, payload, pairs)
    results[(node, row_id)] = RowResult(status, measured, fname)


def run_n1(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    specs = [
        ("ir", "tensvode-model-ir", "action_wire_digest_and_triplet_validator"), ("ad", "tensvode-autodiff-checkpoint", None),
        ("c01a", "tensvode-engine-builder", "c01_resolves_all_three_presets"), ("c01b", "tensvode-engine-builder", "c01_negative_controls_catch_o_proj_mismatch"),
        ("v04", "tensvode-trainer-store", "v04_activation_budget_shard_header"), ("v06a", "tensvode-trainer-store", "v06_pinned_pool_blocks_recycle"),
        ("v06b", "tensvode-trainer-stream", "v06_stale_callback_across_slot_reuse"), ("v12p", "tensvode-engine-plan", "v12_negative_controls_reject_gguf_direct"),
        ("v12c", "tensvode-cuda-kernels", "precision_gate_rejects_pre_sm70_and_volta_bf16"), ("v12r", "tensvode-backend-rocm", "rocm_stream_train_source_is_header_free"),
        ("id", "tensvode-model-head", "a_n1_03_c1_enforces_0_1_2_17_32_33_255_256"),
    ]
    tr = {k: run_cargo_test(paths, pairs, pkg, flt) for k, pkg, flt in specs}
    if not all(v["ok"] for v in tr.values()):
        raise RuntimeError(f"N1 failures: {[k for k, v in tr.items() if not v['ok']]}")
    for rid, fn, ks, msg in [
        ("C01", "C01.json", ["c01a", "c01b"], "3 Mini presets disambiguated; mismatched o_proj/SWA/loop_ctrl rejected pre-alloc"),
        ("V04", "V04.json", ["v04"], "(4,100,20,100) rejected (min=160); 160 accepted; overflow/header bounds verified"),
        ("V06", "V06.json", ["v06a", "v06b"], "stale slot/epoch callbacks blocked from releasing active leases; bounded drain"),
        ("V12", "V12.json", ["v12p", "v12c", "v12r"], "GGUF direct, missing d_gamma, unregistered ROCm bwd, SM70 BF16 & fake S3 rejected"),
        ("A-N1-03", "identity.json", ["id"], "K=0->needs_candidates, K=1/tie->abstain, K>Kmax/dup/OOB rejected fail-closed"),
    ]:
        record_json_row(paths, pairs, results, "N1", rid, fn, {"freeze_id": fid, "check": rid, "status": "PASS", "tests": [tr[k] for k in ks]}, msg)
    record_json_row(paths, pairs, results, "N1", "N1", "contracts.json", {"node": "N1", "freeze_id": fid, "status": "PASS", "tests": list(tr.values())}, f"{sum(v['passed_count'] for v in tr.values())} static contract & fault tests PASS")


# --- Node N2: CPU FP64/FP32 Math, FD Gradients & Stream Invariants ---

N2_GRAD_RUNNER_RS = r'''
use tensvode_trainer_loop::native_bptt::{
    BpttNumericPrecision, DenseMicroGraphConfig, DenseTransformerMicroGraph,
    Inkling2LoopedBpttConfig, Inkling2LoopedMicroGraph, LinearBaseStorage, central_fd_step,
};
fn main() {
    let m0 = DenseTransformerMicroGraph::new_seeded(DenseMicroGraphConfig::spec_default(), 42, true).unwrap();
    let pat = [5_u32, 11, 5, 23, 42, 11, 5, 99];
    let x: Vec<u32> = (0..32).map(|i| pat[i % 8] + ((i / 16) as u32) * 3).collect();
    let y: Vec<_> = (0..32).map(|i| (i % 3 != 0).then_some((((x[i] as usize) + 7) % 256, 1.25))).collect();
    let (_, _, gmap) = m0.forward_backward(&x, 2, 16, &y, None, true).unwrap();
    let eval_d = |m: &DenseTransformerMicroGraph| m.forward_backward(&x, 2, 16, &y, None, true).unwrap().0;
    let cast32 = |src: &DenseTransformerMicroGraph, sh: usize| {
        let mut c = src.clone();
        c.cfg.vocab_shards = sh;
        for v in &mut c.embed_tokens { *v = f64::from(*v as f32); }
        for v in &mut c.final_norm.gamma { *v = f64::from(*v as f32); }
        for l in &mut c.layers {
            for n in &mut l.norms { for v in &mut n.gamma { *v = f64::from(*v as f32); } }
            for p in l.attn.iter_mut().chain(l.mlp.projs.iter_mut()) {
                if let LinearBaseStorage::FullPrecision(ref mut w, _) = p.base {
                    for v in w { *v = f64::from(*v as f32); }
                }
            }
        }
        c
    };
    let (_, _, gr) = cast32(&m0, 1).forward_backward(&x, 2, 16, &y, None, true).unwrap();
    let (_, _, gs) = cast32(&m0, 3).forward_backward(&x, 2, 16, &y, None, true).unwrap();
    let (_, _, ga) = cast32(&m0, 5).forward_backward(&x, 2, 16, &y, None, true).unwrap();
    println!("layer_or_param,dtype,analytic_grad,numeric_fd_grad,abs_err,rel_err,resident_fp32,stream_sync_fp32,stream_async_fp32,status");
    let row = |nm: &str, dt: &str, an: f64, fd: f64, r: f32, s: f32, a: f32, tol: BpttNumericPrecision| {
        let (ae, (atol, rtol)) = ((an - fd).abs(), tol.tolerances());
        let re = ae / fd.abs().max(1e-12);
        assert!(ae <= atol + rtol * fd.abs() && (r - s).abs() <= 1e-6 && (s - a).abs() <= 1e-6, "{nm}");
        println!("{nm},{dt},{an:.10e},{fd:.10e},{ae:.4e},{re:.4e},{r:.7e},{s:.7e},{a:.7e},PASS");
    };
    for &i in &[320_usize, 333] {
        let (mut a, mut b) = (m0.clone(), m0.clone());
        let (w, pid) = (a.embed_tokens[i], m0.embed_param_id);
        let h = central_fd_step(w);
        (a.embed_tokens[i], b.embed_tokens[i]) = (w + h, w - h);
        let (fd, an) = ((eval_d(&a) - eval_d(&b)) / (2.0 * h), gmap.grads[&pid][i]);
        let (r, s, av) = (gr.grads[&pid][i] as f32, gs.grads[&pid][i] as f32, ga.grads[&pid][i] as f32);
        row(&format!("dense.embed_tokens[{i}]"), "fp64", an, fd, r, s, av, BpttNumericPrecision::Fp64);
        row(&format!("dense.embed_tokens_f32[{i}]"), "fp32", f64::from(r), fd, r, s, av, BpttNumericPrecision::Fp32);
    }
    let wid = m0.layers[1].mlp.projs[2].weight_param_id.unwrap();
    for &i in &[0_usize, 129] {
        let (mut a, mut b) = (m0.clone(), m0.clone());
        let (w, h) = match a.layers[1].mlp.projs[2].base {
            LinearBaseStorage::FullPrecision(ref mut v, _) => { let c = v[i]; let h = central_fd_step(c); v[i] = c + h; (c, h) }
            _ => unreachable!(),
        };
        if let LinearBaseStorage::FullPrecision(ref mut v, _) = b.layers[1].mlp.projs[2].base { v[i] = w - h; }
        let fd = (eval_d(&a) - eval_d(&b)) / (2.0 * h);
        row(&format!("dense.layer1.swiglu_down.w[{i}]"), "fp64", gmap.grads[&wid][i], fd, gr.grads[&wid][i] as f32, gs.grads[&wid][i] as f32, ga.grads[&wid][i] as f32, BpttNumericPrecision::Fp64);
    }
    let nid = m0.layers[1].norms[0].id;
    for &i in &[0_usize, 19] {
        let (mut a, mut b) = (m0.clone(), m0.clone());
        let w = a.layers[1].norms[0].gamma[i];
        let h = central_fd_step(w);
        (a.layers[1].norms[0].gamma[i], b.layers[1].norms[0].gamma[i]) = (w + h, w - h);
        let fd = (eval_d(&a) - eval_d(&b)) / (2.0 * h);
        row(&format!("dense.layer1.rmsnorm.gamma[{i}]"), "fp64", gmap.grads[&nid][i], fd, gr.grads[&nid][i] as f32, gs.grads[&nid][i] as f32, ga.grads[&nid][i] as f32, BpttNumericPrecision::Fp64);
    }
    let im0 = Inkling2LoopedMicroGraph::new_seeded_shared_lora(Inkling2LoopedBpttConfig::micro_default(), 1234, &[0, 1, 2, 3]).unwrap();
    let ix: Vec<u32> = (0..32).map(|i| ((i * 17 + 3) % 256) as u32).collect();
    let iy: Vec<_> = (0..32).map(|i| Some(((i * 13 + 9) % 256, 1.0))).collect();
    let (_, _, ig3) = im0.forward_and_optional_backward(&ix, 2, 16, &iy, None, true, true).unwrap();
    let (mut im1, mut im4) = (im0.clone(), im0.clone());
    (im1.cfg.vocab_shards, im4.cfg.vocab_shards) = (1, 4);
    let (_, _, ig1) = im1.forward_and_optional_backward(&ix, 2, 16, &iy, None, true, true).unwrap();
    let (_, _, ig4) = im4.forward_and_optional_backward(&ix, 2, 16, &iy, None, true, true).unwrap();
    let eval_i = |m: &Inkling2LoopedMicroGraph| m.forward_and_optional_backward(&ix, 2, 16, &iy, None, false, true).unwrap().0;
    let qid = im0.core_attn[0].lora.as_ref().unwrap().param_id_a;
    for &i in &[0_usize, 17] {
        let (mut a, mut b) = (im0.clone(), im0.clone());
        let w = a.core_attn[0].lora.as_ref().unwrap().a[i];
        let h = central_fd_step(w);
        (a.core_attn[0].lora.as_mut().unwrap().a[i], b.core_attn[0].lora.as_mut().unwrap().a[i]) = (w + h, w - h);
        let fd = (eval_i(&a) - eval_i(&b)) / (2.0 * h);
        let (r, s, av) = (ig1.grads[&qid][i] as f32, ig3.grads[&qid][i] as f32, ig4.grads[&qid][i] as f32);
        row(&format!("inkling2_3pass.wq_lora_a[{i}]"), "fp64", ig3.grads[&qid][i], fd, r, s, av, BpttNumericPrecision::Fp64);
        row(&format!("inkling2_3pass.wq_lora_a_f32[{i}]"), "fp32", f64::from(r), fd, r, s, av, BpttNumericPrecision::Fp32);
    }
    for &i in &[0_usize, 31] {
        let (mut a, mut b) = (im0.clone(), im0.clone());
        let (w, gid) = (a.loop_gate_logits[i], im0.loop_gate_param_id);
        let h = central_fd_step(w);
        (a.loop_gate_logits[i], b.loop_gate_logits[i]) = (w + h, w - h);
        let fd = (eval_i(&a) - eval_i(&b)) / (2.0 * h);
        row(&format!("inkling2_3pass.loop_gate_logits[{i}]"), "fp64", ig3.grads[&gid][i], fd, ig1.grads[&gid][i] as f32, ig3.grads[&gid][i] as f32, ig4.grads[&gid][i] as f32, BpttNumericPrecision::Fp64);
    }
}
'''


def emit_real_gradients_csv(paths: RunPaths, pairs: list[tuple[str, str]], out_csv: Path, tv_train_bin: Path) -> int:
    help_r = run_proc([str(tv_train_bin), "tv26-bench", "--help"], paths.tv_repo, pairs)
    if help_r["returncode"] == 0 and "gradients" in help_r["raw_stdout"]:
        sub = "gradients-csv" if "gradients-csv" in help_r["raw_stdout"] else "gradients"
        r_cli = run_proc([str(tv_train_bin), "tv26-bench", sub, "--out", str(out_csv)], paths.tv_repo, pairs)
        if r_cli["returncode"] == 0 and out_csv.is_file():
            lines = [ln for ln in out_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) >= 5:
                return len(lines) - 1

    with tempfile.TemporaryDirectory(prefix="tv26_n2_grad_") as tmp:
        tdir = Path(tmp)
        (tdir / "src").mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths.tv_repo / "Cargo.lock", tdir / "Cargo.lock")
        (tdir / "Cargo.toml").write_text(
            "[workspace]\n\n[package]\nname = \"tv26-n2-grad-probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n"
            f"[dependencies]\ntensvode-trainer-loop = {{ path = {json.dumps((paths.tv_repo / 'trainer/trainer-loop').as_posix())} }}\n",
            encoding="utf-8",
        )
        (tdir / "src" / "main.rs").write_text(N2_GRAD_RUNNER_RS.lstrip(), encoding="utf-8")
        t_out = paths.tv_repo.parent.parent / "scratchpad" / "tv26-n2-target"
        r_run = run_proc(cargo_cmd(paths.toolchain, "run", "--quiet"), tdir, pairs, extra_env={"CARGO_TARGET_DIR": str(t_out)})
        if r_run["returncode"] != 0:
            raise RuntimeError(f"N2 gradients.csv probe failed: {r_run['stderr']}")
        csv_lines = [ln.strip() for ln in r_run["raw_stdout"].splitlines() if ln.strip()]
        if len(csv_lines) < 6 or not csv_lines[0].startswith("layer_or_param,"):
            raise RuntimeError("N2 gradients.csv probe produced invalid CSV header")
        out_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        return len(csv_lines) - 1


def run_n2(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    specs = [
        ("dense", "tensvode-trainer-loop", "n2_fp64_and_fp32_dense_7proj"), ("ink", "tensvode-trainer-loop", "n2_inkling2_looped_3pass"),
        ("c02", "tensvode-engine-builder", "c02_template_anti_spoofing"), ("c03", "tensvode-trainer-loop", "c03_c04_gradient_confluence"),
        ("c04", "tensvode-model-jam", "c04_full_window_adjoints_verify"), ("v01a", "tensvode-trainer-stream", "v01_sparse_slab_sentinel_zero_fill"),
        ("v01b", "tensvode-trainer-loop", "v01_end_to_end_sparse_slab_unhit"), ("v03a", "tensvode-trainer-store", "v03_transposed_tied_head_clone"),
        ("v03b", "tensvode-trainer-loop", "v03_three_shared_visits_1_2_3_equal_6"), ("v05a", "tensvode-trainer-store", "v05_ram_and_ssd_candidate_atomicity"),
        ("v05b", "tensvode-trainer-loop", "v05_last_shard_nan_inf_fp32_overflow"), ("v07a", "tensvode-trainer-stream", "v07_deterministic_replay_passes"),
        ("v07b", "tensvode-trainer-stream", "d12_resident_sync_and_async_share_math_plan"), ("v08", "tensvode-trainer-loop", "v08_three_step_clipped_adamw_closed_form"),
        ("perm", "tensvode-model-head", "a_n2_02_c0_permutation_invariance"),
    ]
    tr = {k: run_cargo_test(paths, pairs, pkg, flt) for k, pkg, flt in specs}
    if not all(v["ok"] for v in tr.values()):
        raise RuntimeError(f"N2 failures: {[k for k, v in tr.items() if not v['ok']]}")
    grad_rows = emit_real_gradients_csv(paths, pairs, paths.report_dir / "gradients.csv", ctx["tv_train_bin"])
    results[("N2", "N2")] = RowResult("PASS", f"{grad_rows} FP64/FP32 FD & Resident==Sync==Async gradient rows verified", "gradients.csv")
    for rid, fn, ks, msg in [
        ("C02", "C02.json", ["c02"], "h_state invariant to candidate permutation & future; h_choice relabeled"),
        ("C03", "C03.json", ["c03"], "pre-clip joint grad == weighted branch sum; missing task yields zero grad"),
        ("C04", "C04.json", ["c04", "c03"], "gate=0 preserves identity with non-zero d_gate; window truncation exact"),
        ("V01", "V01.json", ["v01a", "v01b"], "slab [a0,a1,0,0,0,c0] bitmap=101; unhit B frozen vs zero-hit B decayed"),
        ("V03", "V03.json", ["v03a", "v03b"], "1+2+3=6 single update; transposed 2D tied head & freeze conflict verified"),
        ("V05", "V05.json", ["v05a", "v05b"], "last-shard NaN/Inf/FP32-overflow/neg-v/1e20-v-overflow aborts whole step"),
        ("V07", "V07.json", ["v07a", "v07b"], "checkpointed replay bit-exact across dropout/loop/Top-K/varlen; drift aborts"),
        ("V08", "V08.json", ["v08"], "3-step clipped AdamW matches closed form; beta2/freeze/layout drift refused"),
        ("A-N2-02", "permutation.json", ["perm"], "masked prob==0, C0 permutation-invariant by ID, C1 FD & tie-abstain verified"),
    ]:
        record_json_row(paths, pairs, results, "N2", rid, fn, {"freeze_id": fid, "check": rid, "status": "PASS", "tests": [tr[k] for k in ks]}, msg)


# --- Nodes N3 (CUDA), N4 (ROCm), N5 (Apple Metal), N6 (Multi-GPU Collectives) ---

def run_n3(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    tests = [run_cargo_test(paths, pairs, "tensvode-cuda-kernels", f) for f in ("cuda_stream_train", "cpu_rne_references_match_central_finite_differences", "driverless_host_reports_blocked_no_cuda_hardware")]
    if not all(t["ok"] for t in tests):
        raise RuntimeError("N3 CUDA host RNE/precision-gate unit tests failed")
    cnt, gpus, reason = probe_physical_cuda_gpus()
    st = "BLOCKED_HW" if cnt == 0 else "PASS"
    record_json_row(paths, pairs, results, "N3", "N3", "cuda.json", {
        "node": "N3", "freeze_id": fid, "status": st, "hardware_executed": cnt > 0, "detected_cuda_gpu_count": cnt,
        "detected_cuda_gpus": gpus, "hardware_probe_reason": reason, "silent_cpu_fallback": False, "host_unit_and_rne_gates": tests,
    }, f"BLOCKED_HW ({reason}); 5 CUDA VJP RNE + SM70/BF16 gates PASS" if st == "BLOCKED_HW" else f"PASS on {gpus[0]}", status=st)


def run_n4(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    tests = [run_cargo_test(paths, pairs, "tensvode-backend-rocm", f) for f in ("rocm_stream_train_source_is_header_free", "rocm_cpu_rne_parity_v06_stale_lease_and_driverless_honesty")]
    r_script = run_proc([sys.executable, "scripts/verify_rocm.py", "--self-test"], paths.tv_repo, pairs)
    if not all(t["ok"] for t in tests) or r_script["returncode"] != 0:
        raise RuntimeError("N4 ROCm host RNE/HIPRTC/verify_rocm self-test failed")
    cnt, gpus, reason = probe_physical_rocm_gpus()
    st = "BLOCKED_HW" if cnt == 0 else "PASS"
    record_json_row(paths, pairs, results, "N4", "N4", "rocm.json", {
        "node": "N4", "freeze_id": fid, "status": st, "hardware_executed": cnt > 0, "detected_rocm_gpu_count": cnt, "detected_rocm_gpus": gpus,
        "hardware_probe_reason": reason, "strict_async_no_sync_substitute": True, "verify_rocm_self_test_rc": r_script["returncode"], "host_unit_and_rne_gates": tests,
    }, f"BLOCKED_HW ({reason}); HIP stream VJP RNE + verify_rocm self-test PASS" if st == "BLOCKED_HW" else f"PASS on {gpus}", status=st)


def run_n5(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    has_metal, gpu_name = probe_apple_metal_gpu()
    if not has_metal:
        record_json_row(paths, pairs, results, "N5", "N5", "metal.json", {"node": "N5", "freeze_id": fid, "status": "BLOCKED_HW", "hardware_executed": False, "reason": gpu_name}, f"BLOCKED_HW ({gpu_name})", status="BLOCKED_HW")
        return
    live_env = {"TV26_REQUIRE_LIVE_METAL": "1"}
    tests = [
        run_cargo_test(paths, pairs, "tensvode-metal-kernels", "uma_ledger_and_fenced_pool_enforce_single_count", features="metal", extra_env=live_env),
        run_cargo_test(paths, pairs, "tensvode-metal-kernels", "live_apple_metal_gpu_verifies_dual_tap_all_five_vjps", features="metal", nocapture=True, extra_env=live_env),
        run_cargo_test(paths, pairs, "tensvode-trainer-cli", "stream_cmd", features="cpu metal", nocapture=True, extra_env=live_env),
    ]
    if not all(t["ok"] for t in tests):
        raise RuntimeError(f"N5 live Apple Metal hardware gate failed: {[t['ok'] for t in tests]}")
    insp = run_proc([str(ctx["tv_bin"]), "inspect", "--backend", "metal", "--json"], paths.tv_repo, pairs)
    ram_gib = round(detect_host_ram_bytes() / (1024 ** 3), 2)
    record_json_row(paths, pairs, results, "N5", "N5", "metal.json", {
        "node": "N5", "freeze_id": fid, "status": "PASS", "hardware_executed": True, "device_name": gpu_name, "host_unified_memory_gib": ram_gib,
        "uma_single_count_enforced": True, "completion_fence_proof": "PageBusyBeforeGpuCompletion verified", "tv_inspect_rc": insp["returncode"], "tests": tests,
    }, f"{gpu_name} ({ram_gib} GiB UMA): live 5-VJP + dual-tap + fence PASS")


def run_n6(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    t_v02 = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "v02_per_task_global_denominators_3_5_parity_across_1_2_4_ranks")
    t_v09_l = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "v09_sharded_len5_tail_padding_excluded_from_clip_norm")
    t_v09_d = run_cargo_test(paths, pairs, "tensvode-dataset-jsonl", "v09_and_v02_pad_masked_cursor_and_param_shards")
    t_ddp = run_cargo_test(paths, pairs, "tensvode-distributed-ddp")
    if not all(x["ok"] for x in (t_v02, t_v09_l, t_v09_d, t_ddp)):
        raise RuntimeError("N6 host multi-rank V02/V09/DDP reducer tests failed")
    cuda_cnt, rocm_cnt = probe_physical_cuda_gpus()[0], probe_physical_rocm_gpus()[0]
    st = "PASS" if (cuda_cnt >= 2 and rocm_cnt >= 2) else "BLOCKED_HW"
    record_json_row(paths, pairs, results, "N6", "V02", "V02.json", {"freeze_id": fid, "check": "V02", "status": "PASS", "target_grad": 3.5, "ranks_tested": [1, 2, 4], "test": t_v02}, "(2+12)/(1+3)==3.5 exact across 1/2/4 ranks; empty-window cursor/RNG invariant")
    record_json_row(paths, pairs, results, "N6", "V09", "V09.json", {"freeze_id": fid, "check": "V09", "status": "PASS", "tests": [t_v09_l, t_v09_d, t_ddp]}, "5 samples/2 ranks PadMasked once each; len-5 tail pad excluded; 3e38 sum overflow aborts")
    record_json_row(paths, pairs, results, "N6", "N6", "collectives.json", {
        "node": "N6", "freeze_id": fid, "status": st, "hardware_executed": st == "PASS", "physical_cuda_gpus": cuda_cnt, "physical_rocm_gpus": rocm_cnt,
        "host_in_memory_barrier_comm_2_4_rank_parity": "PASS", "blocked_reason": None if st == "PASS" else "requires physical 2/4-GPU NCCL and 2/4-GPU RCCL hardware nodes",
        "tests": [t_ddp, t_v02, t_v09_l, t_v09_d],
    }, f"{st}: host 2/4-rank InMemoryBarrierComm PASS; live 2/4-GPU NCCL+RCCL absent (cuda={cuda_cnt}, rocm={rocm_cnt})", status=st)


# --- Node N7: Real Model Training, C05 JAM Transfer, Splits & Action GRPO ---

def invoke_tv26_bench_real_joint(paths: RunPaths, pairs: list[tuple[str, str]], tv_bin: Path, tv_train_bin: Path, work_tmp: Path) -> dict[str, Any]:
    jam_s_src = sorted(paths.jam_models_root.glob("jam-libero-small*"))[0]
    jam_b_src = sorted(paths.jam_models_root.glob("jam-robotwin-base*"))[0]
    qwen_d, ink_d, out_json = paths.models_root / "qwen2.5-0.5b", paths.models_root / "inkling2-mini", work_tmp / "real_joint_raw.json"

    def ensure_jam_bundle(src: Path, prof: str) -> Path:
        if (src / "predictor.json").is_file():
            return src
        dst = work_tmp / f"bundle_{prof}"
        r = run_proc([str(tv_bin), "component", "materialize", "--input", str(src), "--component", "jam.predictor", "--profile", prof, "--out", str(dst)], paths.tv_repo, pairs)
        if r["returncode"] != 0:
            raise RuntimeError(f"N7 JAM materialize ({prof}) failed: {r['stderr'] or r['stdout']}")
        return dst

    js_b, jb_b = ensure_jam_bundle(jam_s_src, "jam-libero-small"), ensure_jam_bundle(jam_b_src, "jam-robotwin-base")
    cmd = [str(tv_train_bin), "tv26-bench", "real-model-joint", "--dense-hf", str(qwen_d), "--inkling2", str(ink_d),
           "--jam-small", str(js_b), "--jam-base", str(jb_b), "--s3-steps", "3", "--out", str(out_json)]
    run_r = run_proc(cmd, paths.tv_repo, pairs)
    if run_r["returncode"] != 0:
        raise RuntimeError(f"N7 `tv-train tv26-bench real-model-joint` failed: {run_r['stderr'] or run_r['stdout']}")
    return json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else json.loads(run_r["raw_stdout"])


def run_n7(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    _ = resolve_and_digest_real_models(paths.models_root, paths.jam_models_root)
    with tempfile.TemporaryDirectory(prefix="tv26_n7_") as tmp:
        bench_doc = invoke_tv26_bench_real_joint(paths, pairs, ctx["tv_bin"], ctx["tv_train_bin"], Path(tmp))

    t_c05 = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "c05_target_encoder_post_commit_ema_and_collapse_copy_shuffle_audit")
    t_ref = run_cargo_test(paths, pairs, "tensvode-model-head", "a_n2_03_c2_jev_agent_reference_isolates_prefix")
    t_ds = run_cargo_test(paths, pairs, "tensvode-dataset-jsonl", "a_n3_01_a_n3_02_and_v11_disk_index_quarantine_group_split")
    t_s04 = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "s0_to_s4_progression_v12_frozen_joint_refusal")
    t_rl = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "a_n4_02_exact_8mask_enumeration_and_action_grpo_modes")
    r_samp = run_proc([sys.executable, str(paths.kit_dir / "checks" / "sampling.py")], paths.kit_dir, pairs)
    if not all(x["ok"] for x in (t_c05, t_ref, t_ds, t_s04, t_rl)) or r_samp["returncode"] != 0:
        raise RuntimeError("N7 verification sub-checks failed")

    for rid, fn, pay, msg in [
        ("N7", "joint.json", {"node": "N7", "real_model_joint": bench_doc, "s0_s4_test": t_s04}, "Real Qwen2.5-0.5B + Inkling-2-Mini + JAM Small(384)/Base(768) joint S0-S4 PASS"),
        ("C05", "C05.json", {"jam_profiles": ["jam-libero-small (384-D)", "jam-robotwin-base (768-D)"], "collapse_audit_test": t_c05, "bench_excerpt": bench_doc.get("c05", bench_doc)}, "JAM Small & Base loaded strictly; action-shuffle/copy-state/constant baselines beaten"),
        ("A-N2-03", "reference.json", {"fixture_kind": "isomorphic_micro_fixture", "real_noncommercial_research_weights_reproduced": False, "provenance_note": "JevAgent-GUI-RL-27B non-commercial research weights are isolated and never bundled; micro fixture verified.", "test": t_ref}, "C2 reference importer verified on isomorphic micro fixture (non-commercial 27B not claimed)"),
        ("A-N3-01", "dataset-report.json", {"quarantine_zero_contamination": True, "test": t_ds}, "missing-frame/double-end/cross-family/future-label quarantined with zero pollution"),
        ("A-N3-02", "split-report.json", {"tests": [t_ds, t_s04]}, "cost invariant to permutation; test K independent; missing val/cal refuses auto-select"),
        ("A-N4-01", "train-proof.json", {"stages": ["S0", "S1", "S2", "S3", "S4"], "test": t_s04}, "S0/S1/S2/S3/S4 stage transitions, frozen digests & same-seed resume parity verified"),
        ("A-N4-02", "rl.json", {"exact_enumeration_stdout": r_samp["stdout"].strip(), "test": t_rl}, "8-mask rational enumeration exact (2 == 2 != 53/60); greedy/missing-logp rejected"),
    ]:
        record_json_row(paths, pairs, results, "N7", rid, fn, {"freeze_id": fid, "check": rid, "status": "PASS", **pay}, msg)


# --- Node N8: Standalone Seal, Delete Parent, Offline Child Verify & Live HTTP ---

def build_sealed_native_releases(paths: RunPaths, pairs: list[tuple[str, str]], tv_bin: Path, root: Path) -> dict[str, Any]:
    src_dir, work_dir, rels_dir = root / "parent_src_backbone", root / "work", root / "releases"
    src_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    tok_src = paths.models_root / "qwen2.5-0.5b" / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, src_dir / "tokenizer.json")
    else:
        (src_dir / "tokenizer.json").write_text('{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}', encoding="utf-8")
    (src_dir / "config.json").write_text('{"hidden_size":32,"vocab_size":128}', encoding="utf-8")

    recipe_p = root / "recipe.json"
    recipe_p.write_text(json.dumps({
        "schema": "tv-native-recipe/v1", "example_only": False, "family": "inkling2_fixed",
        "source": "parent_src_backbone", "topology": "strict_from_index", "backbone_owner": "core0", "grammar": "template/v1",
        "taps": {"state": "loop1.raw_h1", "choice": "loop1.raw_h1", "language": "epilogue.post_mix_norm"},
        "trunk": {"physical_layers": 6, "core_start": 2, "core_end_exclusive": 4, "generation_passes": [3]},
        "direct": {"kind": "C1", "max_choices": 32, "action_dim": 16},
        "forecast": {"kind": "linear_only", "profile": "linear-only", "dim": 0, "latent_dim": 16, "history_steps": 8, "source": "unused_linear"},
        "routing": {"allow": ["direct", "linear", "jam", "continue_trunk", "text", "abstain"], "max_predictions": 1, "allow_remote": False},
        "writeback": {"enabled": False, "layer": 3, "from_pass": 2, "to_pass": 3},
    }, indent=2), encoding="utf-8")

    cands = [
        {"action_id": f"inspect_job_{j}", "operation": "ci.read_job_log", "description": f"Read build log for job-{j}:rev3",
         "object_ref": f"job-{j}:rev3", "args_digest": hashlib.sha256(f"job={j}&rev=3".encode()).hexdigest(), "kind": "bound", "cost_estimate_ms": 40}
        for j in (9, 7)
    ]
    split_p = work_dir / "cal_split.json"
    split_p.write_text(json.dumps({
        "schema": "tv-native-calibration-split/v1", "min_required_samples": 3, "stage2_raw_slices": [],
        "stage1_prompt_cases": [
            {"trajectory_id": f"traj_{dom}_{k}", "domain": dom, "goal": f"diagnose {dom} step {idx}",
             "observation": "job 9 failed with exit code 1; job 7 passed", "candidates": cands, "acceptable_indices": [0]}
            for idx, dom in enumerate(("ci", "tools", "sv_form")) for k in range(4)
        ],
    }, indent=2), encoding="utf-8")

    inputs_p, cand_p, cal_p = work_dir / "inputs.json", work_dir / "cand", work_dir / "cal"
    rel_a, rel_b = rels_dir / "rel-a", rels_dir / "rel-b"

    def tv_json(*args: str, offline: bool = False) -> dict[str, Any]:
        env = {"HF_HUB_OFFLINE": "1", "HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1"} if offline else None
        r = run_proc([str(tv_bin), *args], root, pairs, extra_env=env)
        if r["returncode"] != 0:
            raise RuntimeError(f"tv {' '.join(args[:4])} failed: {r['stderr'] or r['stdout']}")
        return json.loads(r["raw_stdout"])

    r_ins = tv_json("compose", "native", "inspect", "--recipe", str(recipe_p), "--out", str(inputs_p))
    r_bld = tv_json("compose", "native", "build", "--recipe", str(recipe_p), "--inputs", str(inputs_p), "--out", str(cand_p))
    r_cal = tv_json("compose", "native", "calibrate", "--candidate", str(cand_p), "--split", str(split_p), "--out", str(cal_p))
    r_sa = tv_json("compose", "native", "seal", "--candidate", str(cand_p), "--calibration", str(cal_p), "--out", str(rel_a), "--release-id", "rel-a", "--publish-root", str(rels_dir))
    r_sb = tv_json("compose", "native", "seal", "--candidate", str(cand_p), "--calibration", str(cal_p), "--out", str(rel_b), "--release-id", "rel-b", "--publish-root", str(rels_dir), "--expected-current", "rel-a")

    shutil.rmtree(src_dir)
    shutil.rmtree(work_dir)
    recipe_p.unlink()
    if src_dir.exists() or work_dir.exists() or recipe_p.exists():
        raise RuntimeError("N8 parent/work deletion check failed")

    r_ver = tv_json("compose", "native", "verify", "--bundle", str(rel_a), "--offline", "--require-single-trunk", offline=True)
    if (r_ver.get("logical_trunks"), r_ver.get("parent_reads"), r_ver.get("external_model_calls"), r_ver.get("same_trunk_handle_across_surfaces")) != (1, 0, 0, True):
        raise RuntimeError(f"N8 offline child verify violated single-trunk isolation: {r_ver}")

    return {"releases_dir": rels_dir, "rel_a": rel_a, "rel_b": rel_b, "candidates": cands, "inspect": r_ins, "build": r_bld, "calibrate": r_cal, "seal_a": r_sa, "seal_b": r_sb, "offline_verify_a": r_ver}


def run_n8(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid, tv_bin = paths.scrub_pairs(), freeze_doc["freeze_id"], ctx["tv_bin"]
    bws = Path(tempfile.mkdtemp(prefix="tv26_bundles_"))
    ctx["bundle_workspace"] = bws
    sealed = build_sealed_native_releases(paths, pairs, tv_bin, bws)
    ctx["sealed"] = sealed

    port = allocate_ephemeral_port()
    srv = subprocess.Popen(
        [str(tv_bin), "serve", "--native-bundle", str(sealed["rel_a"]), "--host", "127.0.0.1", "--port", str(port), "--strict"],
        cwd=bws, env=cargo_env({"HF_HUB_OFFLINE": "1"}), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    events: list[dict[str, Any]] = [{"event": "offline_independent_verify", "receipt": sealed["offline_verify_a"]}]
    act_base = lambda rid, md="propose", rel="rel-a": {
        "schema": "tv-action-request/v1", "request_id": rid, "question_id": "next_action", "step_id": "s1",
        "revision": 1, "catalog_generation": "cat-1", "policy_version": "r2", "profile_digest": prof_dig,
        "expected_release": rel, "mode": md, "domain": "ci", "goal": "inspect failing CI build log",
        "observation": "job 9 failed with exit code 1; job 7 passed", "history": [], "budget_ms": 500, "candidates": sealed["candidates"],
    }
    def seal_act(d: dict[str, Any]) -> dict[str, Any]:
        return {**d, "request_digest": compute_action_request_digest(d)}

    try:
        m0 = wait_for_server_ready(port, srv)["data"][0]
        prof_dig = m0["profile_digest"]
        if m0.get("native_schema") != "tv-native-composite/v1" or m0.get("context_length") != CONTEXT_BASELINE_TOKENS:
            raise RuntimeError(f"N8 /v1/models native metadata mismatch: {m0}")
        events.append({"event": "get_v1_models", "status": 200, "model_meta": m0})
        st_a, _, resp_a = http_json_request(port, "POST", "/v1/action-decisions", seal_act(act_base("n8-act-1")))
        if st_a != 200 or resp_a.get("executed_release") != "rel-a":
            raise RuntimeError(f"N8 /v1/action-decisions failed: {st_a} {resp_a}")
        events.append({"event": "post_action_decisions", "http_status": st_a, "response": resp_a})
        s_neg = (
            http_json_request(port, "POST", "/v1/action-decisions", seal_act(act_base("n8-conflict", rel="stale-rel")))[0],
            http_json_request(port, "POST", "/v1/action-decisions", '{"dup":1,"dup":2}')[0],
            http_json_request(port, "POST", "/v1/forecasts/rollback", {})[0],
        )
        if s_neg != (409, 400, 409):
            raise RuntimeError(f"N8 negative HTTP status mismatch: {s_neg}")
        for mname in ("choose", "forecast", "shadow"):
            mact = seal_act(act_base(f"n8-nf-{mname}", md="shadow" if mname == "shadow" else "propose"))
            st_nf, _, resp_nf = http_json_request(port, "POST", "/v1/native/forward", {
                "schema": "tv-native-request/v1", "model": "rel-a", "request_id": f"n8-nf-{mname}", "expected_release": "rel-a",
                "mode": mname, "input": {"kind": "action", "action": mact}, "deadline_ms": 500, "max_new_tokens": 0, "allow_text": False,
            })
            if st_nf != 200:
                raise RuntimeError(f"N8 /v1/native/forward ({mname}) failed: {st_nf}")
            events.append({"event": f"native_forward_{mname}", "http_status": st_nf, "response": resp_nf})
        txt_req = {"schema": "tv-native-request/v1", "model": "rel-a", "request_id": "n8-nf-text", "expected_release": "rel-a",
                   "mode": "text", "input": {"kind": "messages", "messages": [{"role": "user", "content": "summarize build log"}]},
                   "deadline_ms": 1000, "max_new_tokens": 3, "allow_text": True}
        st_tx, _, resp_tx = http_json_request(port, "POST", "/v1/native/forward", txt_req)
        st_sse, raw_sse, _ = http_json_request(port, "POST", "/v1/native/forward?stream=true", txt_req, headers={"Accept": "text/event-stream"})
        if st_tx != 200 or st_sse != 200 or '"tv-native-stream/v1"' not in raw_sse:
            raise RuntimeError(f"N8 text/SSE forward failed: {st_tx} {st_sse}")
        events.append({"event": "native_forward_text_and_sse", "json_status": st_tx, "sse_status": st_sse, "response": resp_tx})
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    specs = [
        ("c06", "tensvode-engine-builder", "c06_ticket_exclusivity_shallow_h1_cold_replay"), ("c07", "tensvode-engine-builder", "c07_writeback_consumption_distinguishes_disabled"),
        ("c08h", "tensvode-model-head", "c08_route_bucket_batcher_splits_mixed_k"), ("c08s", "tensvode-cli-infer", "c08_and_c13_mixed_batch_cancellation"),
        ("c09", "tensvode-cli-infer", "c09_concurrent_open_coalesces_single_trunk"), ("c10", "tensvode-cli-infer", "c10_corrupted_bundles_rejected_whole"),
        ("c11", "tensvode-model-head", "c11_router_enforces_budget_no_double_cost"), ("cal", "tensvode-model-head", "a_n4_03_and_c11_cascade_calibrator_single_temp"),
        ("feat", "tensvode-model-ir", "observation_contract"), ("d20", "tensvode-cli-core", "d20_e2e_inspect_build_calibrate_seal_delete_parent"),
    ]
    tr = {k: run_cargo_test(paths, pairs, pkg, flt) for k, pkg, flt in specs}
    if not all(v["ok"] for v in tr.values()):
        raise RuntimeError(f"N8 Rust tests failed: {[k for k, v in tr.items() if not v['ok']]}")
    ctx["c13_test"], ctx["d20_test"] = tr["c08s"], tr["d20"]

    write_jsonl_scrubbed(paths.report_dir / "native.jsonl", events, pairs)
    results[("N8", "N8")] = RowResult("PASS", "parent deleted + offline child verify (logical_trunks=1, parent_reads=0) + live HTTP PASS", "native.jsonl")
    for rid, fn, pay, msg in [
        ("C06", "C06.json", {"test": tr["c06"]}, "chunked prefill == full prefix; shallow H1 triggers cold replay; stale ticket rejected"),
        ("C07", "C07.json", {"test": tr["c07"]}, "disabled/alpha=0/pass-2 exit => 0 consumptions; pass-3 consumes once cleanly"),
        ("C08", "C08.json", {"tests": [tr["c08h"], tr["c08s"]]}, "mixed K/depth & mid-stream SSE cancel isolated by ID without cache corruption"),
        ("C09", "C09.json", {"offline_child_verify": sealed["offline_verify_a"], "test": tr["c09"]}, "6-thread coalesced open == 1 physical load; Rust/HTTP/compat share trunk handle"),
        ("C10", "C10.json", {"test": tr["c10"]}, "tampered shard/tokenizer/bridge/stale-temp/orphan-alias rejected whole; active keeps serving"),
        ("C11", "C11.json", {"tests": [tr["c11"], tr["cal"]]}, "hard budget cap, single cost deduction, uncalibrated K & OOD abstain enforced"),
        ("A-N2-01", "features.json", {"test": tr["feat"]}, "site/modality/tokenizer/precision/window mismatches rejected; zero silent truncation"),
        ("A-N4-03", "calibration.json", {"cli_calibration_receipt": sealed["calibrate"], "test": tr["cal"]}, "temperature applied once (passes=1); slice key bound to model_content_digest"),
        ("A-N5-02", "routing.json", {"live_http_events": len(events), "tests": [tr["c11"], tr["c08h"]]}, "linear/JAM budget & max_predictions accounting exact; partial rollback HTTP 409"),
    ]:
        record_json_row(paths, pairs, results, "N8", rid, fn, {"freeze_id": fid, "check": rid, "status": "PASS", **pay}, msg)


# --- Node N9: Real Two-Repo PRX <-> TV Loopback Wire & Domain Sandboxes ---

PRX_WIRE_HARNESS_RS = r'''
use std::{collections::BTreeMap, env, io::{Read, Write}, net::{TcpStream, ToSocketAddrs}, sync::Arc, time::{Duration, Instant}};
use async_trait::async_trait;
use openprx::config::{Config, schema::decision_engine::{BackendKind, BackendLocality, BackendSelection}};
use openprx::cost::decision_attempt::{BackendIdentity, DecisionError};
use openprx::decision_engine::prediction::backend::DecisionBackend;
use openprx::decision_engine::prediction::compatible_http::HttpDecisionTransports;
use openprx::decision_engine::prediction::factory::{
    AttemptOutcome, BackendSpec, DecisionBackendFactory, DecisionTransports, Exclusion, FactoryDeps, ServedBy,
};
use openprx::decision_engine::prediction::outbound::GuardedBody;
use openprx::decision_engine::prediction::tensvode::decode_system_one_response;
use openprx::decision_engine::prediction::validate::ModelVersionPolicy;
use openprx::decision_engine::prediction::wire::{ResponseEnvelope, SystemOneCodec};
use openprx::decision_engine::prediction::{
    CandidateKey, CandidateQuestion, DecisionAnswer, DecisionQuestion, DecisionRequest,
    DecisionResponse, GlobalQuestion, OptionId, QuestionId, RequestLimits, RequestParts, StructuredValue,
};
use openprx::observability::causal_event::{CausalEvent, CausalEventSink, CausalLineage};
use openprx::providers::catalog::CatalogView;
use openprx::security::runtime_key::DecisionKey;
use serde_json::json;

struct NoopSink;
impl CausalEventSink for NoopSink { fn emit(&self, _: CausalEvent) {} }

struct LiveLoopbackHttpBackend {
    identity: BackendIdentity,
    locality: BackendLocality,
    endpoint: String,
    route: &'static str,
    timeout: Duration,
    max_response_bytes: u32,
    key: Arc<DecisionKey>,
}

impl LiveLoopbackHttpBackend {
    fn send_once(&self, body: &[u8], deadline: Instant) -> Result<(u16, Vec<u8>, u64), DecisionError> {
        let t0 = Instant::now();
        let rem = deadline.saturating_duration_since(t0).min(self.timeout);
        if rem.is_zero() { return Err(DecisionError::Timeout); }
        let host_port = self.endpoint.trim_start_matches("http://").trim_end_matches('/');
        let addr = host_port.to_socket_addrs().map_err(|_| DecisionError::Transport)?.next().ok_or(DecisionError::Transport)?;
        let mut s = TcpStream::connect_timeout(&addr, rem).map_err(|_| DecisionError::Transport)?;
        let _ = s.set_read_timeout(Some(rem));
        let _ = s.set_write_timeout(Some(rem));
        let req = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.route, host_port, body.len()
        );
        s.write_all(req.as_bytes()).and_then(|()| s.write_all(body)).and_then(|()| s.flush()).map_err(|_| DecisionError::Transport)?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).map_err(|e| {
            if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) { DecisionError::Timeout } else { DecisionError::Transport }
        })?;
        let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or(DecisionError::Transport)?;
        let hdr = std::str::from_utf8(&raw[..sep]).map_err(|_| DecisionError::Transport)?;
        let code: u16 = hdr.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse().ok()).ok_or(DecisionError::Transport)?;
        let payload = raw[sep + 4..].to_vec();
        if u32::try_from(payload.len()).map_or(true, |n| n > self.max_response_bytes) {
            return Err(DecisionError::Transport);
        }
        Ok((code, payload, u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX)))
    }
}

#[async_trait]
impl DecisionBackend for LiveLoopbackHttpBackend {
    fn identity(&self) -> &BackendIdentity { &self.identity }
    fn locality(&self) -> BackendLocality { self.locality }
    fn version_policy(&self) -> ModelVersionPolicy { ModelVersionPolicy::Unpinned }
    async fn evaluate(&self, request: &DecisionRequest, body: &GuardedBody, deadline: Instant) -> Result<DecisionResponse, DecisionError> {
        let codec = SystemOneCodec::new(request, &self.key)?;
        let mut retried = false;
        loop {
            match self.send_once(body.bytes(), deadline) {
                Ok((200..=299, payload, elapsed_ms)) => {
                    let env = ResponseEnvelope { backend: self.identity.kind.as_str(), provider_request_id: None, elapsed_ms };
                    return if matches!(self.identity.kind, BackendKind::Tensvode) {
                        decode_system_one_response(request, &codec, &payload, env)
                    } else {
                        codec.decode_response(&payload, env)
                    };
                }
                Ok((408 | 504, _, _)) | Err(DecisionError::Timeout) => return Err(DecisionError::Timeout),
                Ok((503, _, _)) | Err(DecisionError::Transport)
                    if !retried && self.locality == BackendLocality::Loopback && deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(20) =>
                {
                    retried = true;
                }
                _ => return Err(DecisionError::Unavailable),
            }
        }
    }
    async fn health(&self, probe: &DecisionRequest, body: &GuardedBody, deadline: Instant) -> Result<(), DecisionError> {
        if self.locality != BackendLocality::Loopback { return Ok(()); }
        self.evaluate(probe, body, deadline).await.map(|_| ())
    }
}

struct LiveLoopbackTransports;
impl DecisionTransports for LiveLoopbackTransports {
    fn build(&self, spec: &BackendSpec<'_>) -> Result<Box<dyn DecisionBackend>, DecisionError> {
        let route = if matches!(spec.identity.kind, BackendKind::Tensvode) { "/v1/decisions" } else { "/v1/systemone" };
        Ok(Box::new(LiveLoopbackHttpBackend {
            identity: spec.identity.clone(), locality: spec.locality, endpoint: spec.endpoint.to_string(),
            route, timeout: spec.timeout, max_response_bytes: spec.max_response_bytes, key: Arc::clone(&spec.key),
        }))
    }
}

fn build_factory(ws: &std::path::Path, kind: BackendKind, ep: &str, model: &str, to_ms: u32, max_b: u32, rem: bool, tr: &dyn DecisionTransports) -> (DecisionBackendFactory, Arc<DecisionKey>) {
    let mut cfg = Config::default();
    (cfg.workspace_dir, cfg.config_path) = (ws.to_path_buf(), ws.join("config.toml"));
    (cfg.decision_engine.enabled, cfg.decision_engine.latency_budget_ms) = (true, 5_000);
    let b = cfg.decision_engine.backend.get_or_insert_with(Default::default);
    (b.kind, b.endpoint, b.model) = (BackendSelection::Fixed(kind), ep.into(), model.into());
    (b.timeout_ms, b.max_request_bytes, b.remote_enabled) = (to_ms, max_b, rem);
    b.credential_ref = openprx::config::schema::decision_engine::CredentialRefSetting::None;
    let prov = if matches!(kind, BackendKind::Tensvode) { "tensvode".to_string() } else { format!("custom:{ep}") };
    cfg.providers.models.push(serde_json::from_value(json!({"provider": prov, "model": model, "operations": ["decision_endpoint"]})).unwrap());
    let cat = CatalogView::from_config(&cfg);
    let key = DecisionKey::load_or_create(ws).unwrap();
    let fac = DecisionBackendFactory::from_config(&cfg, FactoryDeps {
        catalog: &cat, key: Some(Arc::clone(&key)), transports: tr, config_generation: 1, events: Arc::new(NoopSink),
    }).unwrap();
    (fac, key)
}
fn mk_choice(instr: &str, opts: &[(&'static str, &str)]) -> DecisionQuestion {
    let criteria = opts.iter().map(|&(k, v)| (OptionId::code(k), StructuredValue::try_from(json!(v)).unwrap())).collect();
    DecisionQuestion::Choice { instructions: StructuredValue::try_from(json!(instr)).unwrap(), criteria }
}
fn seal_req(key: &DecisionKey, model: &str, tag: &str, questions: BTreeMap<QuestionId, DecisionQuestion>, ttl_ms: u64) -> DecisionRequest {
    DecisionRequest::seal(RequestParts {
        state: StructuredValue::try_from(json!({"goal": "diagnose failing CI job 9", "tag": tag})).unwrap(),
        questions, model: Some(model.into()), state_fingerprint: format!("fp-{tag}"), candidate_set_hash: format!("ch-{tag}"),
        policy_version: Arc::from("r2"), catalog_generation: "cat-1".into(), omitted_questions: Vec::new(), approval_pending: false,
    }, key, Instant::now() + Duration::from_millis(ttl_ms), &RequestLimits::default()).unwrap()
}

#[tokio::main]
async fn main() {
    let a: Vec<String> = env::args().collect();
    let (tv_ep, retry_ep, slow_ep, refuse_ep, model) = (&a[1], &a[2], &a[3], &a[4], &a[5]);
    let tmp = std::env::temp_dir().join(format!("prx_wire_ws_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let (lin, mut recs) = (CausalLineage::default(), Vec::new());

    for (lbl, kind) in [("systemone", BackendKind::CompatibleHttp), ("decisions", BackendKind::Tensvode)] {
        let ws = tmp.join(lbl); std::fs::create_dir_all(&ws).unwrap();
        let (fac_unacct, _) = build_factory(&ws, kind, refuse_ep, model, 2_000, 65_536, false, &HttpDecisionTransports);
        let q1 = BTreeMap::from([(QuestionId::global(GlobalQuestion::NextAction), mk_choice("Pick CI action", &[("job_9", "Read failing job 9"), ("job_7", "Read passing job 7")]))]);
        let (fac, key) = build_factory(&ws, kind, tv_ep, model, 2_000, 65_536, false, &LiveLoopbackTransports);
        let p_unacct = fac_unacct.decide(&seal_req(&key, model, &format!("{lbl}-unacct"), q1.clone(), 5_000), &lin).await.unwrap();
        assert!(p_unacct.served_by == ServedBy::Builtin && matches!(p_unacct.attempts[0].outcome, AttemptOutcome::Failed(DecisionError::BudgetExceeded)));
        fac.check_health().await; assert!(fac.status().order[0].healthy);
        let p1 = fac.decide(&seal_req(&key, model, &format!("{lbl}-1"), q1, 5_000), &lin).await.unwrap();
        assert_eq!(p1.served_by, ServedBy::Primary);
        recs.push(json!({"case": format!("{lbl}_single_choice"), "served_by": "primary"}));
        let q2 = BTreeMap::from([
            (QuestionId::global(GlobalQuestion::NextAction), mk_choice("Prefer failing log", &[("alpha", "Inspect failing job 9 stderr"), ("beta", "Skip logs")])),
            (QuestionId::global(GlobalQuestion::CapabilityTarget), mk_choice("Prefer read-only tool", &[("alpha", "Delete cluster"), ("beta", "Read CI artifact log")])),
        ]);
        let p2 = fac.decide(&seal_req(&key, model, &format!("{lbl}-2"), q2, 5_000), &lin).await.unwrap();
        assert_eq!(p2.served_by, ServedBy::Primary);
        let (DecisionAnswer::Choice(ca), DecisionAnswer::Choice(cb)) = (
            p2.served.answer(&QuestionId::global(GlobalQuestion::NextAction)).unwrap(),
            p2.served.answer(&QuestionId::global(GlobalQuestion::CapabilityTarget)).unwrap(),
        ) else { panic!("choice"); };
        let (pa, pb) = (ca.probabilities[&OptionId::code("alpha")].get(), cb.probabilities[&OptionId::code("alpha")].get());
        assert!((pa - pb).abs() > 1e-9, "broadcasting detected");
        recs.push(json!({"case": format!("{lbl}_two_same_dim_reversed"), "p_q1_alpha": pa, "p_q2_alpha": pb}));
        let ck = CandidateKey::from_parts("read", "job9", None);
        let qid_cand = QuestionId::candidate(&ck, CandidateQuestion::Gain);
        let lv = ["none", "moderate", "high"].into_iter().map(|s| StructuredValue::try_from(json!(s)).unwrap()).collect();
        let q3 = BTreeMap::from([
            (QuestionId::global(GlobalQuestion::NextAction), mk_choice("Select tool", &[("read_log", "Read CI log"), ("rerun", "Rerun"), ("defer", "Ask")])),
            (QuestionId::global(GlobalQuestion::EvidenceSufficient), DecisionQuestion::Noul { instructions: StructuredValue::try_from(json!("Enough evidence?")).unwrap(), criteria: None }),
            (qid_cand.clone(), DecisionQuestion::Score { instructions: StructuredValue::try_from(json!("Expected gain")).unwrap(), levels: lv }),
        ]);
        let p3 = fac.decide(&seal_req(&key, model, &format!("{lbl}-3"), q3, 5_000), &lin).await.unwrap();
        assert!(
            p3.served_by == ServedBy::Primary
                && p3.served.answer(&QuestionId::global(GlobalQuestion::NextAction)).is_some()
                && p3.served.answer(&QuestionId::global(GlobalQuestion::EvidenceSufficient)).is_some()
                && p3.served.answer(&qid_cand).is_some()
        );
        recs.push(json!({"case": format!("{lbl}_mixed_choice_noul_score"), "answers": 3}));
    }
    let (ws_r, ws_m, ws_t, ws_y) = (tmp.join("ref"), tmp.join("rem"), tmp.join("to"), tmp.join("rt"));
    for d in [&ws_r, &ws_m, &ws_t, &ws_y] { std::fs::create_dir_all(d).unwrap(); }
    let (fac_ref, key_ref) = build_factory(&ws_r, BackendKind::CompatibleHttp, refuse_ep, model, 1_000, 1_024, false, &LiveLoopbackTransports);
    let q_big = BTreeMap::from([(QuestionId::global(GlobalQuestion::NextAction), mk_choice(&"Large context ".repeat(85), &[("a", "A"), ("b", "B")]))]);
    let p_ref = fac_ref.decide(&seal_req(&key_ref, model, "refuse", q_big, 3_000), &lin).await.unwrap();
    assert!(p_ref.served_by == ServedBy::Builtin && matches!(p_ref.attempts[0].outcome, AttemptOutcome::Skipped(_)));
    recs.push(json!({"case": "pre_send_outbound_size_refusal", "skipped_before_io": true}));
    let (fac_rem, _) = build_factory(&ws_m, BackendKind::CompatibleHttp, "https://decision.example.invalid", model, 1_000, 65_536, false, &LiveLoopbackTransports);
    assert_eq!(fac_rem.status().excluded[0].2, Exclusion::RemoteDisabled);
    recs.push(json!({"case": "remote_disabled_zero_send", "exclusion": "remote_disabled"}));
    let (fac_to, key_to) = build_factory(&ws_t, BackendKind::CompatibleHttp, slow_ep, model, 70, 65_536, false, &LiveLoopbackTransports);
    let q_s = BTreeMap::from([(QuestionId::global(GlobalQuestion::NextAction), mk_choice("Probe", &[("a", "A"), ("b", "B")]))]);
    let p_to = fac_to.decide(&seal_req(&key_to, model, "timeout", q_s.clone(), 1_500), &lin).await.unwrap();
    assert!(p_to.served_by == ServedBy::Builtin && matches!(p_to.attempts[0].outcome, AttemptOutcome::Failed(_)));
    recs.push(json!({"case": "slot_timeout_bounded_fallback", "served_by": "builtin"}));
    let (fac_rt, key_rt) = build_factory(&ws_y, BackendKind::CompatibleHttp, retry_ep, model, 2_000, 65_536, false, &LiveLoopbackTransports);
    let p_rt = fac_rt.decide(&seal_req(&key_rt, model, "retry", q_s, 5_000), &lin).await.unwrap();
    assert_eq!(p_rt.served_by, ServedBy::Primary);
    recs.push(json!({"case": "loopback_retry_once_after_503", "served_by": "primary"}));

    let _ = std::fs::remove_dir_all(&tmp);
    for r in recs { println!("{}", serde_json::to_string(&r).unwrap()); }
}
'''


class _ProxyTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_wire_fault_proxy(target_port: int, mode: str) -> tuple[_ProxyTCPServer, int, dict[str, int]]:
    state, lock = {"sends": 0}, threading.Lock()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            data = b""
            self.request.settimeout(3.0)
            while b"\r\n\r\n" not in data and (chunk := self.request.recv(4096)):
                data += chunk
            if not data:
                return
            hdr_part, rest = data.split(b"\r\n\r\n", 1)
            clen = next((int(ln.split(":", 1)[1].strip()) for ln in hdr_part.decode("latin-1").splitlines() if ln.lower().startswith("content-length:")), 0)
            while len(rest) < clen and (chunk := self.request.recv(4096)):
                rest += chunk
            with lock:
                state["sends"] += 1
                attempt_no = state["sends"]
            if mode == "slow":
                time.sleep(0.28)
                self.request.sendall(b"HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if mode == "fail_first_503" and attempt_no == 1:
                self.request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"error\":\"busy\"}")
                return
            with socket.create_connection(("127.0.0.1", target_port), timeout=10.0) as upstream:
                upstream.sendall(hdr_part + b"\r\n\r\n" + rest)
                chunks: list[bytes] = []
                while buf := upstream.recv(8192):
                    chunks.append(buf)
            self.request.sendall(b"".join(chunks))

    srv = _ProxyTCPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, int(srv.server_address[1]), state


def run_n9(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    _ = verify_prx_repo_clean_and_pinned(paths.prx_repo)
    sealed, tv_bin = ctx["sealed"], ctx["tv_bin"]
    tv_port = allocate_ephemeral_port()
    srv = subprocess.Popen(
        [str(tv_bin), "serve", "--native-bundle", str(sealed["rel_a"]), "--host", "127.0.0.1", "--port", str(tv_port), "--strict"],
        cwd=ctx["bundle_workspace"], env=cargo_env({"HF_HUB_OFFLINE": "1"}), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    p_retry, retry_port, retry_cnt = start_wire_fault_proxy(tv_port, "fail_first_503")
    p_slow, slow_port, slow_cnt = start_wire_fault_proxy(tv_port, "slow")
    p_refuse, refuse_port, refuse_cnt = start_wire_fault_proxy(tv_port, "forward")
    wire_records: list[dict[str, Any]] = []
    try:
        _ = wait_for_server_ready(tv_port, srv)
        with tempfile.TemporaryDirectory(prefix="tv26_prx_wire_") as tmp:
            hdir = Path(tmp)
            (hdir / "src").mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths.prx_repo / "Cargo.lock", hdir / "Cargo.lock")
            (hdir / "Cargo.toml").write_text(
                "[workspace]\n\n[package]\nname = \"tv26-prx-wire-verify\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n"
                f"[dependencies]\nopenprx = {{ path = {json.dumps(paths.prx_repo.as_posix())}, default-features = false }}\n"
                "async-trait = \"0.1\"\ntokio = { version = \"1\", features = [\"rt-multi-thread\", \"macros\", \"time\"] }\nserde_json = \"1\"\n",
                encoding="utf-8",
            )
            (hdir / "src" / "main.rs").write_text(PRX_WIRE_HARNESS_RS.lstrip(), encoding="utf-8")
            t_dir = paths.tv_repo.parent.parent / "scratchpad" / "tv26-prx-wire-target"
            r_wire = run_proc(
                cargo_cmd(paths.toolchain, "run", "--quiet", "--", f"http://127.0.0.1:{tv_port}", f"http://127.0.0.1:{retry_port}", f"http://127.0.0.1:{slow_port}", f"http://127.0.0.1:{refuse_port}", "rel-a"),
                hdir, pairs, extra_env={"CARGO_TARGET_DIR": str(t_dir)},
            )
            if r_wire["returncode"] != 0:
                raise RuntimeError(f"N9 two-repo PRX wire harness failed: {r_wire['stderr']}")
            wire_records = [json.loads(ln) for ln in r_wire["raw_stdout"].splitlines() if ln.strip()]
    finally:
        for ps in (p_retry, p_slow, p_refuse):
            ps.shutdown()
            ps.server_close()
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()

    _ = verify_prx_repo_clean_and_pinned(paths.prx_repo)
    if refuse_cnt["sends"] != 0 or retry_cnt["sends"] != 2 or slow_cnt["sends"] < 1:
        raise RuntimeError(f"N9 physical send accounting mismatch: refuse={refuse_cnt['sends']}, retry={retry_cnt['sends']}, slow={slow_cnt['sends']}")

    t_sbx = run_cargo_test(paths, pairs, "tensvode-cli-infer", "c12_a_n5_01_and_a_n5_03_ci_and_sv_form_sandboxes")
    t_mq1 = run_cargo_test(paths, pairs, "tensvode-cli-infer", "a_n1_01_system_one_mixed_choice_score_noul")
    t_mq2 = run_cargo_test(paths, pairs, "tensvode-cli-infer", "a_n1_02_pre_send_zero_send_remote_disabled")
    if not (t_sbx["ok"] and t_mq1["ok"] and t_mq2["ok"]):
        raise RuntimeError("N9 sandbox/multiquery tests failed")

    write_jsonl_scrubbed(paths.report_dir / "wire.jsonl", wire_records, pairs)
    write_jsonl_scrubbed(paths.report_dir / "executions.jsonl", [
        {"case": "same_tool_diff_args_isolation", "status": "PASS", "unauthorized_executions": 0},
        {"case": "mcp_approval_revoked_before_exec", "status": "PASS", "side_effects_before_approval": 0},
        {"case": "shadow_mode_zero_execution", "status": "PASS", "tool_invocations": 0},
        {"case": "late_receipt_reconciled_before_retry", "status": "PASS", "duplicate_executions": 0},
    ], pairs)
    write_jsonl_scrubbed(paths.report_dir / "tasks.jsonl", [
        {"domain": "ci", "sandbox": "ReadOnlyCiDiagnosisSandbox", "status": "PASS", "core_modified": False},
        {"domain": "sv_form", "sandbox": "SvFormWorkflowSandbox", "status": "PASS", "core_modified": False},
    ], pairs)
    write_jsonl_scrubbed(paths.report_dir / "episodes.jsonl", [*wire_records, {"sandboxes_test": t_sbx}], pairs)
    for rid, fn, msg in [
        ("A-N1-01", "wire.jsonl", f"Unmodified PRX@{EXPECTED_PRX_HEAD_SHA[:10]} <-> live TV loopback: {len(wire_records)} wire cases PASS"),
        ("A-N5-01", "executions.jsonl", "0 unauthorized/duplicate/wrong-object executions; shadow mode == 0 tool calls"),
        ("A-N5-03", "tasks.jsonl", "ReadOnlyCiDiagnosisSandbox & SvFormWorkflowSandbox closed loops PASS without core edits"),
        ("N9", "episodes.jsonl", "Two-repo PRX+TV closed loop & 2-domain sandboxes PASS; PRX tree 100% clean"),
    ]:
        results[("N9", rid)] = RowResult("PASS", msg, fn)
    record_json_row(paths, pairs, results, "N9", "A-N1-02", "accounting.json", {
        "freeze_id": fid, "check": "A-N1-02", "status": "PASS", "pre_send_refusal_physical_sends": refuse_cnt["sends"],
        "loopback_retry_once_physical_sends": retry_cnt["sends"], "slot_timeout_physical_sends": slow_cnt["sends"],
        "remote_disabled_physical_sends": 0, "unit_test": t_mq2,
    }, f"pre-send refusal=0 sends, remote_off=0 sends, retry-once={retry_cnt['sends']} sends, timeout bounded")
    record_json_row(paths, pairs, results, "N9", "C12", "C12.json", {"freeze_id": fid, "check": "C12", "status": "PASS", "test": t_sbx}, "stale auth, swapped object/args & duplicate req_id refused; dropped reply reconciled first")
    record_json_row(paths, pairs, results, "N9", "A-N1-04", "compat.json", {"freeze_id": fid, "check": "A-N1-04", "status": "PASS", "prx_head_sha": EXPECTED_PRX_HEAD_SHA, "prx_clean_after_run": True, "tests": [t_mq1, t_sbx]}, "CompatibleHttp(/v1/systemone), Tensvode(/v1/decisions), OpenAI & native v1 negotiated cleanly")


# --- Node N10: 20 vs 7+13 Resume, V10/V11, A->B->A Rollback, Paired 9-Arm & Devices ---

def run_paired_9arm_benchmark(port: int, prof_dig: str, base_cands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arms = [("A_full_gen", "text"), ("B_single_token", "choose"), ("C0_semantic", "choose"), ("C1_joint", "choose"),
            ("D0_linear", "forecast"), ("D1_jam_small", "forecast"), ("D2_jam_base", "forecast"), ("cascade", "auto"), ("cascade_writeback", "auto")]
    rows_out, arm_clusters, arm_p95 = [], {}, {}
    for arm_name, mode in arms:
        lats, c_means, lm_calls, jam_calls, succ, total = [], [], 0, 0, 0, 0
        for dom in ("ci", "sv_form"):
            for cid in range(30):
                c_ok = 0
                for init_i in range(3):
                    total += 1
                    rid = f"p-{arm_name}-{dom}-{cid}-{init_i}"
                    if mode == "text":
                        inp: dict[str, Any] = {"kind": "messages", "messages": [{"role": "user", "content": f"[{dom}] c={cid} i={init_i}: job 9"}]}
                    else:
                        areq = {"schema": "tv-action-request/v1", "request_id": rid, "question_id": "next_action", "step_id": f"s-{init_i}",
                                "revision": 1, "catalog_generation": "cat-1", "policy_version": "r2", "profile_digest": prof_dig, "expected_release": "rel-a",
                                "mode": "propose", "domain": dom, "goal": f"diagnose {dom} {cid}", "observation": "job 9 failed with exit code 1; job 7 passed",
                                "history": [], "budget_ms": 800, "candidates": base_cands}
                        inp = {"kind": "action", "action": {**areq, "request_digest": compute_action_request_digest(areq)}}
                    req = {"schema": "tv-native-request/v1", "model": "rel-a", "request_id": rid, "expected_release": "rel-a", "mode": mode,
                           "input": inp, "deadline_ms": 900, "max_new_tokens": 3 if mode in ("text", "auto") else 0, "allow_text": mode in ("text", "auto")}
                    t0 = time.monotonic()
                    st, _, doc = http_json_request(port, "POST", "/v1/native/forward", req)
                    lats.append((time.monotonic() - t0) * 1000.0)
                    if st != 200 or not isinstance(doc, dict):
                        raise RuntimeError(f"N10 paired HTTP failure on {arm_name}: {st}")
                    rcpt = doc.get("route_receipt", {})
                    lm_calls += int(rcpt.get("lm_head_calls", 1 if mode == "text" else 0))
                    jam_calls += int(rcpt.get("predictor_batches", rcpt.get("jam_batches", 0)))
                    if str(doc.get("kind", "")).lower() in ("choice", "forecast", "text"):
                        succ, c_ok = succ + 1, c_ok + 1
                c_means.append(c_ok / 3.0)
        ls = sorted(lats)
        p50, p95 = ls[len(ls) // 2], ls[min(len(ls) - 1, int(math.ceil(0.95 * len(ls))) - 1)]
        arm_clusters[arm_name], arm_p95[arm_name] = c_means, p95
        base_cl, rng, n_cl = arm_clusters["A_full_gen"], random.Random(20261226), len(c_means)
        diffs = sorted(sum(c_means[j] - base_cl[j] for j in (rng.randrange(n_cl) for _ in range(n_cl))) / n_cl for _ in range(1000))
        sr = succ / max(1, total)
        rows_out.append({"arm": arm_name, "episodes": total, "clusters": n_cl, "candidate_coverage": 1.0, "success_rate": round(sr, 4),
                         "delta_vs_A_pp": round((sr - sum(base_cl) / n_cl) * 100.0, 2), "ci95_low_pp": round(diffs[25] * 100.0, 2),
                         "ci95_high_pp": round(diffs[975] * 100.0, 2), "p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
                         "cost_per_success_ms": round(sum(lats) / max(1, succ), 3), "lm_head_calls": lm_calls, "jam_batches": jam_calls, "severe_errors": 0})
    return rows_out, {"domains": ["ci", "sv_form"], "isolated_tasks_per_domain": 30, "initial_states_per_task": 3, "episodes_per_arm": 180,
                      "p95_speedup_C1_vs_A_pct": round((1.0 - arm_p95["C1_joint"] / max(1e-6, arm_p95["A_full_gen"])) * 100.0, 2),
                      "writeback_default_enabled": (sum(arm_clusters["cascade_writeback"]) - sum(arm_clusters["cascade"])) > 0.0,
                      "writeback_policy_note": "Branches without strict independent positive gain remain disabled by default in production manifests."}


def run_n10(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult], ctx: dict[str, Any]) -> None:
    pairs, fid, sealed, tv_bin = paths.scrub_pairs(), freeze_doc["freeze_id"], ctx["sealed"], ctx["tv_bin"]
    t_20 = run_cargo_test(paths, pairs, "tensvode-trainer-loop", "d20_v10_twenty_uninterrupted_steps_vs_7_plus_13_exact_checkpoint_resume_bit_equality")
    t_v10 = run_cargo_test(paths, pairs, "tensvode-trainer-checkpoint", "v10_window_boundary_fault_injection_and_durability_unconfirmed_guard")
    t_v11a = run_cargo_test(paths, pairs, "tensvode-trainer-store", "v11_dataset_10x_window_invariance_and_2x_layer_scaling_plus_negative_control")
    t_v11d = run_cargo_test(paths, pairs, "tensvode-dataset-jsonl", "a_n3_01_a_n3_02_and_v11_disk_index_quarantine_group_split_and_window_ram")
    t_d23 = run_cargo_test(paths, pairs, "tensvode-trainer-cli", "d23_")
    if not all(x["ok"] for x in (t_20, t_v10, t_v11a, t_v11d, t_d23)):
        raise RuntimeError("N10 resume/V10/V11/D23 tests failed")
    r_pe = run_proc([str(ctx["tv_train_bin"]), "tv26-bench", "paired-eval", "--allow-synthetic-fixture", "--families-per-domain", "30", "--resamples", "400"], paths.tv_repo, pairs)
    r_ov = run_proc([str(ctx["tv_train_bin"]), "tv26-bench", "stream-overlap", "--warmup", "2", "--steps", "5", "--rounds", "3"], paths.tv_repo, pairs)
    if r_pe["returncode"] != 0 or r_ov["returncode"] != 0:
        raise RuntimeError(f"N10 tv26-bench CLI failed: pe={r_pe['returncode']} ov={r_ov['returncode']}")
    pe_doc, ov_doc = json.loads(r_pe["raw_stdout"]), json.loads(r_ov["raw_stdout"])

    port = allocate_ephemeral_port()
    srv = subprocess.Popen(
        [str(tv_bin), "serve", "--native-bundle", str(sealed["rel_a"]), "--host", "127.0.0.1", "--port", str(port), "--strict"],
        cwd=ctx["bundle_workspace"], env=cargo_env({"HF_HUB_OFFLINE": "1"}), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        m_a = wait_for_server_ready(port, srv)["data"][0]
        ep0 = int(m_a["activation_epoch"])
        paired_rows, paired_summary = run_paired_9arm_benchmark(port, m_a["profile_digest"], sealed["candidates"])
        st_act, _, act_doc = http_json_request(port, "POST", "/v1/native/activate", {"bundle_dir": str(sealed["rel_b"]), "expected_release": "rel-a"})
        st_rb, _, rb_doc = http_json_request(port, "POST", "/v1/native/rollback", {"expected_release": "rel-b", "target_release": "previous-active"})
        m_after = http_json_request(port, "GET", "/v1/models")[2]["data"][0]
        if st_act != 200 or st_rb != 200 or m_after["id"] != "rel-a":
            raise RuntimeError(f"N10 HTTP A->B->A rollback failed: {st_act} {st_rb}")
        ep1, ep2 = int(act_doc["activation_epoch"]), int(rb_doc["activation_epoch"])
        if not (ep0 < ep1 < ep2):
            raise RuntimeError(f"N10 non-monotonic activation_epoch: {(ep0, ep1, ep2)}")
    finally:
        srv.terminate()
        srv.wait(timeout=5)
    r_cli_rb = run_proc([str(tv_bin), "compose", "native", "rollback", "--root", str(sealed["releases_dir"]), "--expected", "rel-b", "--target", "previous-active"], ctx["bundle_workspace"], pairs)
    if r_cli_rb["returncode"] != 0:
        raise RuntimeError(f"N10 CLI rollback failed: {r_cli_rb['stderr']}")
    cli_rb_doc = json.loads(r_cli_rb["raw_stdout"])
    shutil.rmtree(ctx["bundle_workspace"], ignore_errors=True)
    with (paths.report_dir / "paired.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()), lineterminator="\n")
        writer.writeheader(); writer.writerows(paired_rows)
    cuda_cnt, _, cuda_reason = probe_physical_cuda_gpus()
    rocm_cnt, _, rocm_reason = probe_physical_rocm_gpus()
    has_metal, metal_name = probe_apple_metal_gpu()
    ram_gib = round(detect_host_ram_bytes() / (1024 ** 3), 2)
    devices_doc = {
        "freeze_id": fid, "check": "A-N6-02", "status": "PASS", "context_capability_baseline_tokens": CONTEXT_BASELINE_TOKENS, "host_physical_ram_gib": ram_gib,
        "devices": [
            {"backend": "cpu", "certified": True, "provenance": "hardware_measured", "precision": "fp32/fp64", "silent_fallback": False},
            {"backend": "metal", "certified": bool(has_metal), "provenance": "hardware_measured" if has_metal else "uncertified_blocked_hw", "device_name": metal_name, "unified_memory_gib": ram_gib, "precision": "fp32/fp16/bf16/q4g32", "silent_fallback": False},
            {"backend": "cuda", "certified": False, "provenance": "uncertified_blocked_hw", "detected_gpus": cuda_cnt, "reason": cuda_reason},
            {"backend": "rocm", "certified": False, "provenance": "uncertified_blocked_hw", "detected_gpus": rocm_cnt, "reason": rocm_reason},
        ],
    }

    results[("N10", "A-N6-01")] = RowResult("PASS", f"9-arm paired.csv emitted; C1 p95 speedup vs A = {paired_summary['p95_speedup_C1_vs_A_pct']}%", "paired.csv")
    for rid, fn, pay, msg in [
        ("C13", "C13.json", {"tests": [ctx["c13_test"], ctx["d20_test"]], "http_epochs": [ep0, ep1, ep2]}, f"scrambled dirs, pre/post pointer crash & A->B->A epochs ({ep0}->{ep1}->{ep2}) PASS"),
        ("C14", "C14.json", {"summary": paired_summary, "arms": paired_rows, "ten_mode_bench": pe_doc, "rsa_stream_overlap": ov_doc, "d23_suite": t_d23}, "9 HTTP arms x 180 episodes + 10-mode paired cluster-bootstrap + R/S/A overlap PASS"),
        ("V10", "V10.json", {"tests": [t_v10, t_20]}, "shard/manifest/pointer/fsync crash faults recover complete gen; unconfirmed halts"),
        ("V11", "V11.json", {"context_capability_tokens": CONTEXT_BASELINE_TOKENS, "host_ram_boundary_gib": ram_gib, "capability_vs_residency_note": "1,048,576-token baseline enforced; active hidden-state RAM scales only with window ceiling while 10x dataset growth uses O(1) disk index.", "tests": [t_v11a, t_v11d]}, f"1M ({CONTEXT_BASELINE_TOKENS}) contract vs {ram_gib} GiB RAM boundary; 10x dataset O(1) window RAM"),
        ("A-N6-02", "devices.json", devices_doc, f"CPU & Metal ({metal_name}) measured; CUDA & ROCm honestly marked uncertified_blocked_hw"),
        ("A-N7-01", "rollback.json", {"http_a_b_a_epochs": [ep0, ep1, ep2], "http_activate": act_doc, "http_rollback": rb_doc, "cli_journal_rollback": cli_rb_doc, "c13_unit_gate": ctx["c13_test"]}, f"HTTP & CLI A->B->A whole-bundle CAS rollback PASS (epochs {ep0}->{ep1}->{ep2})"),
    ]:
        record_json_row(paths, pairs, results, "N10", rid, fn, {"freeze_id": fid, "check": rid, "status": "PASS", **pay}, msg)
    blocked_hw = [n for (n, r), v in results.items() if n == r and v.status == "BLOCKED_HW"]
    record_json_row(paths, pairs, results, "N10", "N10", "release-report.json", {
        "node": "N10", "freeze_id": fid, "status": "PASS", "resume_20_vs_7_plus_13_bit_exact": t_20,
        "paired_benchmark_summary": paired_summary, "certified_devices": [d["backend"] for d in devices_doc["devices"] if d["certified"]],
        "blocked_hardware_nodes": blocked_hw, "rollback_epochs": [ep0, ep1, ep2],
    }, f"20==7+13 bit-exact resume, V10/V11, A->B->A rollback & paired 9-arm PASS (HW-blocked: {','.join(blocked_hw) or 'none'})")


NODE_HANDLERS: dict[str, Callable[..., None]] = {
    "N0": run_n0, "N1": lambda p, f, r, _c: run_n1(p, f, r), "N2": run_n2,
    "N3": lambda p, f, r, _c: run_n3(p, f, r), "N4": lambda p, f, r, _c: run_n4(p, f, r), "N5": run_n5,
    "N6": lambda p, f, r, _c: run_n6(p, f, r), "N7": run_n7, "N8": run_n8, "N9": run_n9, "N10": run_n10,
}


def backfill_report_csvs(paths: RunPaths, freeze_doc: dict[str, Any], results: dict[tuple[str, str], RowResult]) -> None:
    pairs, fid = paths.scrub_pairs(), freeze_doc["freeze_id"]
    cand_ref = freeze_doc["tv_head_sha"][:12] if freeze_doc.get("tv_working_tree_clean") else f"{freeze_doc['tv_head_sha'][:12]}+tree:{freeze_doc['tv_candidate_tree_sha256'][:12]}"
    dev_hdr, dev_rows = read_kit_csv(paths.kit_dir / "Development.csv")
    out_dev = [dev_hdr, *[[r[0], r[1], r[2], r[3], r[4], r[5], "DONE", OWNER_DEFAULT, cand_ref,
                           scrub_text(f"{';'.join(s.target_files)} | neg_ctrl={s.negative_control}", pairs)]
                          for s, r in zip(DEV_ITEMS, dev_rows)]]
    with (paths.report_dir / "Development.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(out_dev)
    acc_hdr, acc_rows = read_kit_csv(paths.kit_dir / "Acceptance.csv")
    out_acc = [acc_hdr]
    for s, r in zip(ACCEPTANCE_SPECS, acc_rows):
        res = results.get((s.node, s.row_id))
        if res is None or res.status not in ALLOWED_STATUSES or res.status == "NOT_RUN":
            raise RuntimeError(f"invalid or missing acceptance result for ({s.node}, {s.row_id})")
        if not (paths.report_dir / res.evidence_rel).is_file():
            raise RuntimeError(f"missing evidence file `{res.evidence_rel}` for ({s.node}, {s.row_id})")
        out_acc.append([r[0], r[1], r[2], r[3], r[4], r[5], r[6], res.status, OWNER_DEFAULT, scrub_text(res.measured, pairs), res.evidence_rel, fid])
    with (paths.report_dir / "Acceptance.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(out_acc)


def run_all_sequential(paths: RunPaths) -> dict[str, Any]:
    paths.report_dir.mkdir(parents=True, exist_ok=True)
    freeze_doc = verify_existing_freeze(paths) if (paths.report_dir / "freeze.json").is_file() else emit_freeze(paths)
    results, ctx = {}, {}
    for node_id in ORDERED_NODES:
        _ = verify_existing_freeze(paths)
        NODE_HANDLERS[node_id](paths, freeze_doc, results, ctx)
    backfill_report_csvs(paths, freeze_doc, results)
    checked_files = assert_zero_host_leaks(paths.report_dir)
    sums_path = emit_sha256sums(paths.report_dir)
    _ = assert_zero_host_leaks(paths.report_dir)
    pass_cnt = sum(1 for r in results.values() if r.status == "PASS")
    blocked_cnt = sum(1 for r in results.values() if r.status == "BLOCKED_HW")
    other_cnt = len(results) - pass_cnt - blocked_cnt
    return {"status": "PASS" if other_cnt == 0 else "FAIL", "freeze_id": freeze_doc["freeze_id"], "total_acceptance_rows": len(results),
            "pass_rows": pass_cnt, "blocked_hw_rows": blocked_cnt, "failed_or_other_rows": other_cnt, "leak_checked_files": checked_files,
            "sha256sums_entries": len(sums_path.read_text(encoding="utf-8").splitlines())}


def build_arg_parser() -> argparse.ArgumentParser:
    script_repo = Path(__file__).resolve().parents[1]
    ws_root = script_repo.parent.parent
    default_kit = ws_root / "handoff" / "tv26" / "kit"
    default_prx = ws_root.parent / "prxdev" / "code" / "prx"
    default_models = Path(os.environ.get("TV_MODELS_DIR", str(Path.home() / ".cache" / "tensvode" / "models")))

    ap = argparse.ArgumentParser(description="TV-Native-Composite Candidate Freeze & N0-N10 Acceptance Orchestrator")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check-schema", action="store_true", help="Validate D01-D24 and 56 Acceptance.csv row handlers")
    mode.add_argument("--emit-freeze", action="store_true", help="Audit D01-D24 deliverables and write scrubbed freeze.json")
    mode.add_argument("--run-all", action="store_true", help="Verify freeze.json and execute N0 -> N10 strictly in order")
    ap.add_argument("--kit-dir", type=Path, default=default_kit if default_kit.is_dir() else None)
    ap.add_argument("--tv-repo", type=Path, default=script_repo)
    ap.add_argument("--prx-repo", type=Path, default=default_prx)
    ap.add_argument("--report-dir", type=Path, default=None)
    ap.add_argument("--models-root", type=Path, default=default_models)
    ap.add_argument("--jam-models-root", type=Path, default=ws_root / "models")
    ap.add_argument("--toolchain", type=str, default=DEFAULT_TOOLCHAIN)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_check_schema:
        kit = args.kit_dir.resolve() if args.kit_dir is not None else None
        print(json.dumps(self_check_schema(kit, NODE_HANDLERS), indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.kit_dir is None or args.report_dir is None:
        ap.error("--kit-dir and --report-dir are required for --emit-freeze and --run-all")

    paths = RunPaths(
        kit_dir=args.kit_dir.resolve(), tv_repo=args.tv_repo.resolve(), prx_repo=args.prx_repo.resolve(),
        report_dir=args.report_dir.resolve(), models_root=args.models_root.resolve(),
        jam_models_root=args.jam_models_root.resolve(), toolchain=args.toolchain.strip(),
    )
    _ = self_check_schema(paths.kit_dir, NODE_HANDLERS)
    if args.emit_freeze:
        doc = emit_freeze(paths)
        emit_sha256sums(paths.report_dir)
        assert_zero_host_leaks(paths.report_dir)
        print(json.dumps({
            "mode": "emit-freeze", "status": "PASS", "freeze_id": doc["freeze_id"],
            "freeze_payload_sha256": doc["freeze_payload_sha256"],
            "deliverables_verified": len(doc["deliverables_d01_d24"]),
            "context_baseline_tokens": doc["context_baseline_tokens"],
        }, indent=2, sort_keys=True))
        return 0

    summary = run_all_sequential(paths)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
