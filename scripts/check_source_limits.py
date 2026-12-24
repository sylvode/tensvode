#!/usr/bin/env python3
"""Tensvode source physical line limit (2,000 hard / 1,201 soft), LF & filename checker."""
from __future__ import annotations
from pathlib import Path
import argparse
import re
import subprocess
import sys
import tempfile

HARD_LIMIT = 2000
SOFT_WARN = 1200

SOURCE_EXTS = {
    ".rs", ".metal", ".cu", ".cuh", ".hip", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".py", ".sh", ".toml",
}
EXEMPT_NAMES = {"Cargo.lock", "LICENSE", "LICENSE-APACHE", "LICENSE-MIT"}
EXEMPT_EXTS = {".md", ".json", ".jsonl", ".safetensors", ".gguf", ".tiktoken"}

BANNED_STEM_PATTERNS = [
    re.compile(r"^(utils|helpers|common|misc)$"),
    re.compile(r"^(part|ops|file|mod)_?\d+$"),
]


def count_physical_lines(raw: bytes) -> tuple[int, bool]:
    """Count physical lines: CRLF counts as 1 newline; trailing non-empty line counts as 1."""
    has_crlf = b"\r\n" in raw or b"\r" in raw
    if not raw:
        return 0, False
    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    newline_count = normalized.count(b"\n")
    if normalized.endswith(b"\n"):
        return newline_count, has_crlf
    return newline_count + 1, has_crlf


def is_checked_source(rel_path: str, full_path: Path) -> bool:
    name = Path(rel_path).name
    if name in EXEMPT_NAMES:
        return False
    suf = Path(rel_path).suffix.lower()
    if suf in EXEMPT_EXTS:
        return False
    if suf in SOURCE_EXTS or name == "build.rs":
        return True
    if not suf and full_path.is_file():
        head = full_path.read_bytes()[:64]
        if head.startswith(b"#!"):
            return True
    return False


def check_filename_hygiene(rel_path: str) -> str | None:
    p = Path(rel_path)
    if p.suffix == ".rs" and p.name not in ("lib.rs", "main.rs", "build.rs", "mod.rs"):
        stem = p.stem.lower()
        for pat in BANNED_STEM_PATTERNS:
            if pat.match(stem):
                return f"banned non-cohesive filename `{p.name}` at `{rel_path}`"
    return None


def scan_repo(repo_root: Path) -> tuple[list[str], list[str], int]:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in res.stdout.splitlines() if line.strip()]
    if not tracked:
        # Fallback if files are staged/untracked prior to commit
        tracked = [
            str(p.relative_to(repo_root))
            for p in sorted(repo_root.rglob("*"))
            if p.is_file() and ".git" not in p.parts and "target" not in p.parts
        ]

    warnings: list[str] = []
    errors: list[str] = []
    checked = 0
    for rel in sorted(tracked):
        fpath = repo_root / rel
        if not fpath.is_file() or not is_checked_source(rel, fpath):
            continue
        checked += 1
        bad_name = check_filename_hygiene(rel)
        if bad_name:
            errors.append(bad_name)
        lines, has_crlf = count_physical_lines(fpath.read_bytes())
        if has_crlf:
            errors.append(f"{rel}: contains CRLF/CR line endings (LF required)")
        if lines > HARD_LIMIT:
            errors.append(f"{rel}: {lines} lines exceeds hard ceiling {HARD_LIMIT}")
        elif lines > SOFT_WARN:
            warnings.append(f"{rel}: {lines} lines exceeds soft warning threshold {SOFT_WARN}")
    return warnings, errors, checked


def run_self_tests() -> None:
    # 5 bootstrap self-test cases: 0, 2000, 2001, CRLF, no-trailing-newline
    assert count_physical_lines(b"") == (0, False)
    assert count_physical_lines(b"fn a() {}\n" * 2000) == (2000, False)
    assert count_physical_lines(b"fn a() {}\n" * 2001) == (2001, False)
    assert count_physical_lines(b"let x = 1;\r\nlet y = 2;\r\n") == (2, True)
    assert count_physical_lines(b"let x = 1;\nlet y = 2;") == (2, False)
    assert count_physical_lines(b"single_line_without_lf") == (1, False)
    assert check_filename_hygiene("kv-cache/kv-arena/src/utils.rs") is not None
    assert check_filename_hygiene("kv-cache/kv-arena/src/part1.rs") is not None
    assert check_filename_hygiene("kv-cache/kv-arena/src/page_pool.rs") is None

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / "empty.rs").write_bytes(b"")
        (root / "exact2000.rs").write_bytes(b"// line\n" * 2000)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        warns, errs, cnt = scan_repo(root)
        assert cnt == 2 and not errs and len(warns) == 1

        (root / "over2001.rs").write_bytes(b"// line\n" * 2001)
        (root / "crlf.rs").write_bytes(b"// a\r\n")
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        _, errs2, _ = scan_repo(root)
        assert len(errs2) == 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        print("check_source_limits.py: 5 mandatory self-test cases + filename hygiene PASSED")

    warnings, errors, checked = scan_repo(args.repo.resolve())
    for w in warnings:
        print(f"WARN: {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if errors:
        return 1
    print(f"check_source_limits.py: scanned {checked} tracked source files (0 errors, {len(warnings)} warnings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
