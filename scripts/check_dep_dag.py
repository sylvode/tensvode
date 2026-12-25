#!/usr/bin/env python3
"""Tensvode 5-tuple dependency graph & architectural layer boundary auditor."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        from pip._vendor import tomli as tomllib  # type: ignore[no-redef]

# Domain ordering ranks (higher rank may depend on allowed lower/peer domains; never reverse)
SUBSYSTEM_DOMAIN = {
    "core": "core",
    "quant": "quant_contract",
    "backend": "backend_impl_or_contract",
    "cpu": "hw_impl",
    "metal": "hw_impl",
    "cuda": "hw_impl",
    "cann": "hw_impl",
    "kv-cache": "data_model",
    "loader": "data_model",
    "model": "data_model",
    "decode": "infer_orch",
    "runtime": "infer_orch",
    "engine": "engine_facade",
    "cli": "entry_tool",
    "server": "entry_service",
    "benchmark": "bench_tool",
    "autodiff": "train_low",
    "dataset": "train_low",
    "optimizer": "train_low",
    "finetune": "train_low",
    "distributed": "train_low",
    "distillation": "train_high",
    "trainer": "train_high",
    "export": "train_export",
}

BACKEND_STUBS = {
    "tensvode-backend-vulkan",
    "tensvode-backend-rocm",
    "tensvode-backend-intel",
    "tensvode-backend-wgpu",
}


QUANT_ORCH_CRATES = {
    "tensvode-quant-calibration",
    "tensvode-quant-planner",
    "tensvode-quant-lowering",
    "tensvode-quant-recovery",
}

EXPECTED_WORKSPACE_MEMBERS = 229

# External async/QUIC crates strictly isolated inside `tensvode-server-quic` (Spec §2.2 / §10.2).
QUIC_ISOLATED_EXTERNAL_DEPS: set[str] = {
    "tokio",
    "tokio-util",
    "tokio-rustls",
    "tokio-tungstenite",
    "quinn",
    "quinn-proto",
    "quinn-udp",
}
QUIC_ISOLATED_OWNER_CRATES: set[str] = {"tensvode-server-quic"}

# Reviewed 40-edge whitelist for existing crates -> quant/* direct normal/build dependencies (§3.2).
# Domain budgets: backend_contract <= 2, hw_impl <= 10, data_model <= 8, infer_orch <= 1,
# train_low <= 3, train_export <= 4, train_high/entry <= 2, engine_facade <= 7, entry_tool <= 3.
ALLOWED_EXISTING_TO_QUANT_EDGES: set[tuple[str, str]] = {
    # backend_contract (2)
    ("tensvode-backend-device", "tensvode-quant-core"),
    ("tensvode-backend-dispatch", "tensvode-quant-ir"),
    # hw_impl (10)
    ("tensvode-cpu-quant", "tensvode-quant-ops"),
    ("tensvode-cpu-quant", "tensvode-quant-codec"),
    ("tensvode-metal-quant", "tensvode-quant-ops"),
    ("tensvode-metal-kernels", "tensvode-quant-codec"),
    ("tensvode-cuda-quant", "tensvode-quant-ops"),
    ("tensvode-cuda-kernels", "tensvode-quant-codec"),
    ("tensvode-backend-rocm", "tensvode-quant-core"),
    ("tensvode-backend-vulkan", "tensvode-quant-core"),
    ("tensvode-backend-wgpu", "tensvode-quant-core"),
    ("tensvode-backend-intel", "tensvode-quant-core"),
    # data_model (8)
    ("tensvode-model-ir", "tensvode-quant-ir"),
    ("tensvode-model-moe", "tensvode-quant-ops"),
    ("tensvode-model-linear", "tensvode-quant-ops"),
    ("tensvode-loader-quant", "tensvode-quant-codec"),
    ("tensvode-loader-gguf", "tensvode-quant-core"),
    ("tensvode-loader-safetensors", "tensvode-quant-core"),
    ("tensvode-kv-core", "tensvode-quant-core"),
    ("tensvode-kv-simd", "tensvode-quant-codec"),
    # infer_orch (1)
    ("tensvode-runtime-lifecycle", "tensvode-quant-ir"),
    # train_low (3)
    ("tensvode-optimizer-quant", "tensvode-quant-core"),
    ("tensvode-finetune-qlora", "tensvode-quant-codec"),
    ("tensvode-distributed-core", "tensvode-quant-core"),
    # train_export (4)
    ("tensvode-export-gguf", "tensvode-quant-codec"),
    ("tensvode-export-quantize", "tensvode-quant-calibration"),
    ("tensvode-export-qat", "tensvode-quant-recovery"),
    ("tensvode-export-layout", "tensvode-quant-pack"),
    # train_high / train_entry (2)
    ("tensvode-trainer-loop", "tensvode-quant-recovery"),
    ("tensvode-trainer-cli", "tensvode-quant-recovery"),
    # engine_facade (7)
    ("tensvode-engine-plan", "tensvode-quant-lowering"),
    ("tensvode-engine-plan", "tensvode-quant-ir"),
    ("tensvode-engine-builder", "tensvode-quant-pack"),
    ("tensvode-engine-builder", "tensvode-quant-calibration"),
    ("tensvode-engine-builder", "tensvode-quant-ops"),
    ("tensvode-engine-builder", "tensvode-quant-lowering"),
    ("tensvode-engine-sdk", "tensvode-quant-ir"),
    # entry_tool (3)
    ("tensvode-cli-core", "tensvode-quant-bench"),
    ("tensvode-cli-core", "tensvode-quant-pack"),
    ("tensvode-cli-infer", "tensvode-quant-ir"),
}


def classify_pkg(pkg_name: str, rel_dir: str) -> str:
    top = rel_dir.split("/")[0]
    if pkg_name == "tensvode-quant-bench":
        return "bench_tool"
    if pkg_name in QUANT_ORCH_CRATES:
        return "quant_orch"
    if top == "quant":
        return "quant_contract"
    if pkg_name in BACKEND_STUBS:
        return "hw_impl"
    if top == "backend":
        return "backend_contract"
    if pkg_name.endswith("-bench") or top == "benchmark":
        return "bench_tool"
    if pkg_name == "tensvode-trainer-cli":
        return "train_entry"
    if pkg_name == "tensvode-export-verify":
        return "export_verify"
    return SUBSYSTEM_DOMAIN[top]


ALLOWED_DOMAIN_DEPS = {
    "core": {"core"},
    "quant_contract": {"core", "quant_contract"},
    "backend_contract": {"core", "quant_contract", "backend_contract"},
    "quant_orch": {"core", "quant_contract", "backend_contract", "quant_orch"},
    "hw_impl": {"core", "quant_contract", "backend_contract", "hw_impl"},
    "data_model": {"core", "quant_contract", "backend_contract", "data_model"},
    "infer_orch": {"core", "quant_contract", "backend_contract", "data_model", "infer_orch"},
    "engine_facade": {
        "core", "quant_contract", "backend_contract", "quant_orch",
        "hw_impl", "data_model", "infer_orch", "engine_facade",
    },
    "entry_service": {"core", "quant_contract", "infer_orch", "engine_facade", "entry_service"},
    "entry_tool": {
        "core", "quant_contract", "quant_orch", "data_model",
        "infer_orch", "engine_facade", "entry_service", "bench_tool", "entry_tool",
    },
    "bench_tool": {
        "core", "quant_contract", "backend_contract", "quant_orch",
        "hw_impl", "data_model", "infer_orch", "engine_facade", "entry_service", "bench_tool",
    },
    "train_low": {"core", "quant_contract", "backend_contract", "hw_impl", "data_model", "train_low"},
    "train_high": {
        "core", "quant_contract", "quant_orch", "backend_contract",
        "data_model", "train_low", "train_high",
    },
    "train_export": {
        "core", "quant_contract", "quant_orch", "data_model", "train_low", "train_export",
    },
    "export_verify": {"core", "quant_contract", "data_model", "engine_facade", "train_export", "export_verify"},
    "train_entry": {
        "core", "quant_contract", "quant_orch", "backend_contract", "hw_impl", "data_model",
        "engine_facade", "train_low", "train_high", "train_export", "export_verify", "train_entry",
    },
}


def validate_edge(edge: tuple[str, str, str, str, str], pkg_domains: dict[str, str], pkg_top: dict[str, str]) -> str | None:
    src, dst, kind, _target, _feat = edge
    if src == dst:
        return f"self-dependency {src} -> {dst}"
    d_src = pkg_domains[src]
    d_dst = pkg_domains[dst]

    # Parallel hardware backends must not cross-depend (except distributed-nccl -> cuda-buffer/stream)
    if d_src == "hw_impl" and d_dst == "hw_impl" and pkg_top[src] != pkg_top[dst]:
        return f"cross-backend dependency forbidden: {src} ({pkg_top[src]}) -> {dst} ({pkg_top[dst]})"

    if d_src == "train_low" and d_dst == "hw_impl":
        if not (
            (src == "tensvode-distributed-nccl" and pkg_top[dst] == "cuda")
            or (src == "tensvode-distributed-hccl" and pkg_top[dst] == "cann")
        ):
            return f"training lower crate {src} cannot directly depend on hardware backend {dst}"

    # Explicit architectural boundary invariants
    if src.startswith("tensvode-decode-") and dst == "tensvode-runtime-scheduler":
        return f"decode cannot callback runtime-scheduler: {src} -> {dst}"
    if src.startswith("tensvode-model-") and dst.startswith("tensvode-runtime-"):
        return f"model cannot depend on runtime: {src} -> {dst}"
    if src.startswith("tensvode-server-") and dst == "tensvode-engine-sdk":
        return f"server crate cannot depend on engine-sdk (EvalInspectionApi isolation): {src} -> {dst}"

    if kind in ("normal", "build"):
        if d_dst not in ALLOWED_DOMAIN_DEPS[d_src]:
            return f"forbidden domain edge ({kind}): {src} [{d_src}] -> {dst} [{d_dst}]"
        if not src.startswith("tensvode-quant-") and dst.startswith("tensvode-quant-"):
            if (src, dst) not in ALLOWED_EXISTING_TO_QUANT_EDGES:
                return f"unreviewed existing->quant edge ({kind}): {src} [{d_src}] -> {dst} [{d_dst}]"
    return None


def validate_external_dep(src: str, ext_pkg: str, kind: str) -> str | None:
    if ext_pkg in QUIC_ISOLATED_EXTERNAL_DEPS and src not in QUIC_ISOLATED_OWNER_CRATES:
        return (
            f"forbidden async/QUIC external dependency ({kind}): {src} -> {ext_pkg} "
            f"(allowed ONLY in {sorted(QUIC_ISOLATED_OWNER_CRATES)})"
        )
    return None


def detect_cycle(adj: dict[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    parent: dict[str, str] = {}

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        for v in sorted(adj.get(u, ())):
            st = state.get(v, 0)
            if st == 1:
                cycle = [v, u]
                cur = u
                while cur != v and cur in parent:
                    cur = parent[cur]
                    cycle.append(cur)
                cycle.reverse()
                return cycle
            if st == 0:
                parent[v] = u
                res = dfs(v)
                if res:
                    return res
        state[u] = 2
        return None

    for node in sorted(adj):
        if state.get(node, 0) == 0:
            cyc = dfs(node)
            if cyc:
                return cyc
    return None


def audit_workspace(repo_root: Path) -> tuple[int, set[tuple[str, str, str, str, str]], list[str]]:
    root_toml = tomllib.loads((repo_root / "Cargo.toml").read_text(encoding="utf-8"))
    members = root_toml["workspace"]["members"]
    errors: list[str] = []
    if len(members) != EXPECTED_WORKSPACE_MEMBERS or len(set(members)) != EXPECTED_WORKSPACE_MEMBERS:
        errors.append(f"Expected {EXPECTED_WORKSPACE_MEMBERS} unique workspace members, got {len(members)}")

    pkg_domains: dict[str, str] = {}
    pkg_top: dict[str, str] = {}
    manifest_feature_map: dict[tuple[str, str], list[str]] = {}

    for m in members:
        ctoml = tomllib.loads((repo_root / m / "Cargo.toml").read_text(encoding="utf-8"))
        pname = ctoml["package"]["name"]
        if not pname.startswith("tensvode-"):
            errors.append(f"Non-conforming package name `{pname}` in {m}")
        pkg_domains[pname] = classify_pkg(pname, m)
        pkg_top[pname] = m.split("/")[0]
        feats = ctoml.get("features", {})
        for fname, fitems in feats.items():
            for item in fitems:
                if item.startswith("dep:"):
                    manifest_feature_map.setdefault((pname, item[4:]), []).append(fname)

    # Static TOML 5-tuple extraction (includes unactivated optional & target-specific edges!)
    five_tuples: set[tuple[str, str, str, str, str]] = set()
    for m in members:
        ctoml = tomllib.loads((repo_root / m / "Cargo.toml").read_text(encoding="utf-8"))
        src = ctoml["package"]["name"]

        def collect_section(sec_dict: dict, kind: str, target_cfg: str) -> None:
            for dep_key, dep_val in sec_dict.items():
                pkg = dep_val.get("package", dep_key) if isinstance(dep_val, dict) else dep_key
                if not pkg.startswith("tensvode-"):
                    ext_err = validate_external_dep(src, pkg, kind)
                    if ext_err:
                        errors.append(ext_err)
                    continue
                is_opt = isinstance(dep_val, dict) and bool(dep_val.get("optional", False))
                feats = manifest_feature_map.get((src, dep_key), ["optional"] if is_opt else ["always"])
                for ft in feats:
                    five_tuples.add((src, pkg, kind, target_cfg, ft))

        collect_section(ctoml.get("dependencies", {}), "normal", "*")
        collect_section(ctoml.get("build-dependencies", {}), "build", "*")
        collect_section(ctoml.get("dev-dependencies", {}), "dev", "*")
        for tcfg, tblocks in ctoml.get("target", {}).items():
            collect_section(tblocks.get("dependencies", {}), "normal", tcfg)
            collect_section(tblocks.get("build-dependencies", {}), "build", tcfg)
            collect_section(tblocks.get("dev-dependencies", {}), "dev", tcfg)

    # Cross-check against `cargo metadata`
    meta_out = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(meta_out.stdout)
    meta_names = {pkg["name"] for pkg in meta["packages"]}
    static_names = set(pkg_domains.keys())
    if len(meta["packages"]) != EXPECTED_WORKSPACE_MEMBERS or meta_names != static_names:
        errors.append(
            f"cargo metadata packages ({len(meta['packages'])}) mismatch expected {EXPECTED_WORKSPACE_MEMBERS} or static member set"
        )

    for pkg in meta["packages"]:
        src = pkg["name"]
        for dep in pkg["dependencies"]:
            dst = dep["name"]
            kind = dep["kind"] or "normal"
            if not dst.startswith("tensvode-"):
                ext_err = validate_external_dep(src, dst, kind)
                if ext_err:
                    errors.append(ext_err)
                continue
            tcfg = dep["target"] or "*"
            ft = "optional" if dep["optional"] else "always"
            # Verify covered in our 5-tuple set
            matched = any(t[0] == src and t[1] == dst and t[2] == kind and t[3] == tcfg for t in five_tuples)
            if not matched:
                five_tuples.add((src, dst, kind, tcfg, ft))

    adj_normal: dict[str, set[str]] = {}
    for edge in sorted(five_tuples):
        err = validate_edge(edge, pkg_domains, pkg_top)
        if err:
            errors.append(err)
        if edge[2] in ("normal", "build"):
            adj_normal.setdefault(edge[0], set()).add(edge[1])

    cyc = detect_cycle(adj_normal)
    if cyc:
        errors.append(f"Dependency cycle detected: {' -> '.join(cyc)}")

    return len(members), five_tuples, errors


def run_self_tests(pkg_domains: dict[str, str], pkg_top: dict[str, str]) -> None:
    # Positive allowed-edge self-test cases
    assert validate_edge(("tensvode-kv-scheduler", "tensvode-kv-arena", "normal", "*", "always"), pkg_domains, pkg_top) is None
    assert validate_edge(("tensvode-cli-bench", "tensvode-bench-core", "normal", "*", "always"), pkg_domains, pkg_top) is None
    assert validate_edge(("tensvode-engine-builder", "tensvode-loader-tokenizer", "normal", "*", "always"), pkg_domains, pkg_top) is None
    # Negative forbidden-edge self-test cases (MUST be blocked!)
    assert validate_edge(("tensvode-backend-core", "tensvode-cuda-core", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-runtime-core", "tensvode-trainer-cli", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-runtime-executor", "tensvode-cli-infer", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-trainer-loop", "tensvode-export-verify", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-cpu-core", "tensvode-cuda-core", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    # Q01 mandatory 5 quant reverse-edge negative self-tests (§3.2)
    assert validate_edge(("tensvode-core-dtype", "tensvode-quant-core", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-quant-core", "tensvode-backend-device", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-quant-ops", "tensvode-cpu-quant", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-metal-quant", "tensvode-cuda-quant", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert validate_edge(("tensvode-engine-sdk", "tensvode-quant-bench", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    # Realtime async/QUIC isolation negative & positive self-tests
    assert validate_external_dep("tensvode-server-quic", "tokio", "normal") is None
    assert validate_external_dep("tensvode-server-quic", "quinn", "normal") is None
    assert validate_external_dep("tensvode-server-ws", "tokio", "normal") is not None
    assert validate_external_dep("tensvode-server-stream", "tokio", "normal") is not None
    assert validate_external_dep("tensvode-engine-core", "quinn", "normal") is not None
    assert validate_external_dep("tensvode-cli-infer", "tokio", "normal") is not None
    assert validate_edge(("tensvode-server-ws", "tensvode-engine-sdk", "normal", "*", "always"), pkg_domains, pkg_top) is not None
    assert len(ALLOWED_EXISTING_TO_QUANT_EDGES) <= 40
    assert detect_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) is not None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    count, edges, errors = audit_workspace(repo)
    if args.self_test:
        root_toml = tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))
        p_dom = {f"tensvode-{m.split('/')[1]}": classify_pkg(f"tensvode-{m.split('/')[1]}", m) for m in root_toml["workspace"]["members"]}
        p_top = {f"tensvode-{m.split('/')[1]}": m.split("/")[0] for m in root_toml["workspace"]["members"]}
        run_self_tests(p_dom, p_top)
        print("check_dep_dag.py: positive & negative 5-tuple DAG boundary self-tests PASSED")

    for e in errors:
        print(f"DAG ERROR: {e}", file=sys.stderr)
    if errors:
        return 1
    print(f"check_dep_dag.py: verified {count} workspace packages and {len(edges)} 5-tuple dependency edges (0 violations, acyclic)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
