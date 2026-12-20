#!/usr/bin/env python3
"""Isolated fault-injection and happy-path test suite for scripts/install.sh."""

from __future__ import annotations

import functools
import hashlib
import http.server
import os
import platform
import shutil
import socketserver
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"


def detect_expected_target() -> str:
    sys_name = platform.system()
    mach = platform.machine()
    if sys_name == "Darwin":
        if mach in ("arm64", "aarch64"):
            return "aarch64-apple-darwin"
        if mach == "x86_64":
            return "x86_64-apple-darwin"
    elif sys_name == "Linux":
        if mach in ("x86_64", "amd64"):
            return "x86_64-unknown-linux-gnu"
        if mach in ("aarch64", "arm64"):
            return "aarch64-unknown-linux-gnu"
    raise RuntimeError(f"unsupported host platform: {sys_name}/{mach}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_archive(
    dest_tar: Path,
    version: str,
    target: str,
    include_tv: bool = True,
    include_train: bool = True,
    tv_script: str = "#!/bin/sh\necho 'tv 0.6.0'\n",
    train_script: str = "#!/bin/sh\necho 'tv-train 0.6.0'\n",
) -> None:
    stage_name = f"tensvode-{version}-{target}"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / stage_name
        stage.mkdir(parents=True)
        if include_tv:
            tv_p = stage / "tv"
            tv_p.write_text(tv_script, encoding="utf-8")
            tv_p.chmod(0o755)
        if include_train:
            tr_p = stage / "tv-train"
            tr_p.write_text(train_script, encoding="utf-8")
            tr_p.chmod(0o755)
        with tarfile.open(dest_tar, "w:gz") as tf:
            tf.add(stage, arcname=stage_name)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class FixtureServer:
    def __init__(self, root: Path) -> None:
        self.root = root
        handler = functools.partial(QuietHandler, directory=str(root))
        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *_: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def seed_prior_install(install_dir: Path) -> tuple[str, str]:
    install_dir.mkdir(parents=True, exist_ok=True)
    prior_tv = "#!/bin/sh\necho 'prior-tv-sentinel'\n"
    prior_train = "#!/bin/sh\necho 'prior-train-sentinel'\n"
    (install_dir / "tv").write_text(prior_tv, encoding="utf-8")
    (install_dir / "tv").chmod(0o755)
    (install_dir / "tv-train").write_text(prior_train, encoding="utf-8")
    (install_dir / "tv-train").chmod(0o755)
    return prior_tv, prior_train


def assert_prior_intact(install_dir: Path, prior_tv: str, prior_train: str, label: str) -> None:
    got_tv = (install_dir / "tv").read_text(encoding="utf-8")
    got_train = (install_dir / "tv-train").read_text(encoding="utf-8")
    assert got_tv == prior_tv, f"[{label}] prior tv binary was modified!"
    assert got_train == prior_train, f"[{label}] prior tv-train binary was modified!"
    leftovers = [p.name for p in install_dir.iterdir() if p.name.startswith(".")]
    assert not leftovers, f"[{label}] leftover temporary files in install dir: {leftovers}"


def run_installer(env_overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in (
        "TV_VERSION",
        "TV_INSTALL_DIR",
        "TV_FROM_SOURCE",
        "TV_ALLOW_SOURCE_FALLBACK",
        "TV_RELEASE_BASE_URL",
        "TV_RELEASE_API_URL",
    ):
        env.pop(key, None)
    env.update(env_overrides)
    return subprocess.run(
        ["sh", str(INSTALL_SH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def assert_failed_closed(res: subprocess.CompletedProcess[str], label: str) -> None:
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"[{label}] expected non-zero exit, got 0\n{combined}"
    assert "installation complete" not in combined, f"[{label}] printed success on failure!\n{combined}"
    assert "installed official prebuilt package" not in combined, (
        f"[{label}] printed prebuilt success on failure!\n{combined}"
    )


def main() -> int:
    target = detect_expected_target()
    version = "v0.6.0"
    archive_name = f"tensvode-{version}-{target}.tar.gz"

    with tempfile.TemporaryDirectory(prefix="tv_install_test_") as tmp_str:
        tmp = Path(tmp_str)
        srv_root = tmp / "server"
        srv_root.mkdir()

        # (a) Missing release archive
        case_a_srv = srv_root / "missing"
        case_a_srv.mkdir()
        # (b) SHA-256 mismatch
        case_b_srv = srv_root / "bad_sha"
        case_b_srv.mkdir()
        make_archive(case_b_srv / archive_name, version, target)
        (case_b_srv / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {archive_name}\n", encoding="utf-8")

        # (c) Corrupt tarball with matching SHA-256
        case_c_srv = srv_root / "corrupt_tar"
        case_c_srv.mkdir()
        (case_c_srv / archive_name).write_bytes(b"not-a-valid-gzip-tarball-payload")
        (case_c_srv / "SHA256SUMS.txt").write_text(
            f"{sha256_file(case_c_srv / archive_name)}  {archive_name}\n",
            encoding="utf-8",
        )

        # (d1) Tarball missing tv
        case_d1_srv = srv_root / "missing_tv"
        case_d1_srv.mkdir()
        make_archive(case_d1_srv / archive_name, version, target, include_tv=False, include_train=True)
        (case_d1_srv / "SHA256SUMS.txt").write_text(
            f"{sha256_file(case_d1_srv / archive_name)}  {archive_name}\n",
            encoding="utf-8",
        )

        # (d2) Tarball missing tv-train
        case_d2_srv = srv_root / "missing_train"
        case_d2_srv.mkdir()
        make_archive(case_d2_srv / archive_name, version, target, include_tv=True, include_train=False)
        (case_d2_srv / "SHA256SUMS.txt").write_text(
            f"{sha256_file(case_d2_srv / archive_name)}  {archive_name}\n",
            encoding="utf-8",
        )

        # (g) Valid release archive + SHA256SUMS.txt
        case_ok_srv = srv_root / "ok"
        case_ok_srv.mkdir()
        make_archive(case_ok_srv / archive_name, version, target)
        (case_ok_srv / "SHA256SUMS.txt").write_text(
            f"{sha256_file(case_ok_srv / archive_name)}  {archive_name}\n",
            encoding="utf-8",
        )

        with FixtureServer(srv_root) as base_url:
            # Case (a): missing release archive
            inst_a = tmp / "inst_a"
            p_tv, p_tr = seed_prior_install(inst_a)
            res_a = run_installer(
                {
                    "TV_VERSION": version,
                    "TV_INSTALL_DIR": str(inst_a),
                    "TV_RELEASE_BASE_URL": f"{base_url}/missing",
                }
            )
            assert_failed_closed(res_a, "a:missing_archive")
            assert_prior_intact(inst_a, p_tv, p_tr, "a:missing_archive")
            print("[PASS] (a) missing release archive fails closed and preserves prior install")

            # Case (b): SHA-256 mismatch
            inst_b = tmp / "inst_b"
            p_tv, p_tr = seed_prior_install(inst_b)
            res_b = run_installer(
                {
                    "TV_VERSION": version,
                    "TV_INSTALL_DIR": str(inst_b),
                    "TV_RELEASE_BASE_URL": f"{base_url}/bad_sha",
                }
            )
            assert_failed_closed(res_b, "b:sha256_mismatch")
            assert "SHA-256 mismatch" in res_b.stderr, res_b.stderr
            assert_prior_intact(inst_b, p_tv, p_tr, "b:sha256_mismatch")
            print("[PASS] (b) SHA-256 mismatch fails closed and preserves prior install")

            # Case (c): corrupt tarball
            inst_c = tmp / "inst_c"
            p_tv, p_tr = seed_prior_install(inst_c)
            res_c = run_installer(
                {
                    "TV_VERSION": version,
                    "TV_INSTALL_DIR": str(inst_c),
                    "TV_RELEASE_BASE_URL": f"{base_url}/corrupt_tar",
                }
            )
            assert_failed_closed(res_c, "c:corrupt_tarball")
            assert_prior_intact(inst_c, p_tv, p_tr, "c:corrupt_tarball")
            print("[PASS] (c) corrupt tarball fails closed and preserves prior install")

            # Case (d): tarball missing tv or tv-train
            for sub, tag in (("missing_tv", "d1:missing_tv"), ("missing_train", "d2:missing_tv_train")):
                inst_d = tmp / f"inst_{sub}"
                p_tv, p_tr = seed_prior_install(inst_d)
                res_d = run_installer(
                    {
                        "TV_VERSION": version,
                        "TV_INSTALL_DIR": str(inst_d),
                        "TV_RELEASE_BASE_URL": f"{base_url}/{sub}",
                    }
                )
                assert_failed_closed(res_d, tag)
                assert_prior_intact(inst_d, p_tv, p_tr, tag)
            print("[PASS] (d) tarball missing tv or tv-train fails closed and preserves prior install")

            # Case (e): unwritable install directory (skip only if running as root uid 0)
            inst_e = tmp / "inst_e"
            p_tv, p_tr = seed_prior_install(inst_e)
            if os.geteuid() != 0:
                inst_e.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
                try:
                    res_e = run_installer(
                        {
                            "TV_VERSION": version,
                            "TV_INSTALL_DIR": str(inst_e),
                            "TV_RELEASE_BASE_URL": f"{base_url}/ok",
                        }
                    )
                    assert_failed_closed(res_e, "e:unwritable_dir")
                finally:
                    inst_e.chmod(0o755)
                assert_prior_intact(inst_e, p_tv, p_tr, "e:unwritable_dir")
                print("[PASS] (e) unwritable install directory fails closed and preserves prior install")
            else:
                print("[SKIP] (e) unwritable dir test skipped under uid 0")

            # Case (f): pinned version must NEVER silently drift to default branch source build
            inst_f = tmp / "inst_f"
            p_tv, p_tr = seed_prior_install(inst_f)
            spy_dir = tmp / "spy_bin"
            spy_dir.mkdir()
            spy_log = tmp / "spy_invoked.log"
            for tool in ("git", "cargo"):
                sp = spy_dir / tool
                sp.write_text(
                    f"#!/bin/sh\necho '{tool} invoked' >> '{spy_log}'\nexit 99\n",
                    encoding="utf-8",
                )
                sp.chmod(0o755)
            res_f = run_installer(
                {
                    "PATH": f"{spy_dir}:{os.environ.get('PATH', '')}",
                    "TV_VERSION": "v9.9.9-nonexistent",
                    "TV_ALLOW_SOURCE_FALLBACK": "1",
                    "TV_INSTALL_DIR": str(inst_f),
                    "TV_RELEASE_BASE_URL": f"{base_url}/missing",
                }
            )
            assert_failed_closed(res_f, "f:pinned_no_silent_drift")
            assert not spy_log.exists(), f"[f] git/cargo was invoked despite pinned TV_VERSION!\n{spy_log.read_text()}"
            assert_prior_intact(inst_f, p_tv, p_tr, "f:pinned_no_silent_drift")
            print("[PASS] (f) pinned TV_VERSION refuses silent source fallback even with TV_ALLOW_SOURCE_FALLBACK=1")

            # Case (g): clean happy-path install verifying both binaries work
            inst_g = tmp / "inst_g"
            seed_prior_install(inst_g)
            res_g = run_installer(
                {
                    "TV_VERSION": version,
                    "TV_INSTALL_DIR": str(inst_g),
                    "TV_RELEASE_BASE_URL": f"{base_url}/ok",
                }
            )
            assert res_g.returncode == 0, f"[g] happy path failed:\n{res_g.stdout}\n{res_g.stderr}"
            assert "installed official prebuilt package" in res_g.stdout, res_g.stdout
            tv_out = subprocess.check_output([str(inst_g / "tv"), "--version"], text=True).strip()
            tr_out = subprocess.check_output([str(inst_g / "tv-train"), "--version"], text=True).strip()
            assert tv_out == "tv 0.6.0", f"unexpected tv output: {tv_out}"
            assert tr_out == "tv-train 0.6.0", f"unexpected tv-train output: {tr_out}"
            leftovers = [p.name for p in inst_g.iterdir() if p.name.startswith(".")]
            assert not leftovers, f"[g] leftover temp files: {leftovers}"
            print(f"[PASS] (g) happy-path prebuilt install verified ({tv_out}, {tr_out})")

    print("ALL 7/7 INSTALL.SH FAULT-INJECTION & HAPPY-PATH TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
