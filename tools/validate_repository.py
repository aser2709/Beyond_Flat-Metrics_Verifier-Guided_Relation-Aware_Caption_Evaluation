#!/usr/bin/env python3
"""Model-free validation for the thesis code snapshot.

The checks deliberately avoid importing GPU/model dependencies. They validate
source syntax, frozen formula identity, repository hygiene, JSON summaries, and
portable active paths.
"""

from __future__ import annotations

import ast
import json
import py_compile
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOTS = [
    ROOT / "src",
    ROOT / "third_party" / "lavis_patch",
    ROOT / "tools",
    ROOT / "tests",
]

REQUIRED_PATHS = [
    ROOT / "README.md",
    ROOT / "CITATION.cff",
    ROOT / "LICENSE_STATUS.md",
    ROOT / "THIRD_PARTY_NOTICE.md",
    ROOT / "configs" / "paths.example.env",
    ROOT / "src" / "pipeline" / "run_pipeline.sh",
    ROOT / "src" / "relation_scoring" / "stage08r12f_locked_b020_g010_universal_rawonly.sh",
    ROOT / "src" / "relation_scoring" / "locked_formula_reference.py",
    ROOT / "src" / "evaluation" / "stage08r12h_score_and_evaluate.py",
    ROOT / "results" / "pascal_sugarcrepe" / "FINAL_LOCKED_RESULTS.json",
    ROOT / "results" / "scenegraph_raw_b" / "B_LOCKED_RAW_HIFI_RESULTS.json",
]

FORBIDDEN_SUFFIXES = {
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
    ".npy",
    ".npz",
    ".jpg",
    ".jpeg",
    ".png",
    ".pyc",
    ".pyo",
}

FORBIDDEN_DIR_NAMES = {
    "__pycache__",
    ".venv",
    "venv",
    "site-packages",
}

PRIVATE_PATH_RE = re.compile(r"/home/(?:aali|lm1)(?:/|\b)|[A-Za-z]:\\(?:Users|Projects|Data|Program Files|Windows)\\")
CREDENTIAL_RE = re.compile(
    r"BEGIN [A-Z ]*PRIVATE KEY"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|gh[pousr]_[A-Za-z0-9_]{30,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
)

TEXT_SUFFIXES = {
    ".py",
    ".sh",
    ".bash",
    ".env",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".cfg",
    ".txt",
    ".md",
    ".tsv",
    ".csv",
}

ACTIVE_SCAN_ROOTS = [
    ROOT / "src",
    ROOT / "third_party" / "lavis_patch",
    ROOT / "configs",
    ROOT / "tools",
    ROOT / "tests",
    ROOT / ".github",
]


def fail(message: str) -> None:
    raise RuntimeError(message)


def iter_files(roots: list[Path]):
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and ".git" not in path.parts and path not in seen:
                seen.add(path)
                yield path


def validate_required_paths() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_PATHS if not path.is_file()]
    if missing:
        fail("missing required files: " + ", ".join(missing))
    print(f"PASS required files: {len(REQUIRED_PATHS)}")


def validate_python_syntax() -> None:
    files = [path for path in iter_files(SOURCE_ROOTS) if path.suffix == ".py"]
    for path in files:
        py_compile.compile(str(path), doraise=True)
    print(f"PASS Python syntax: {len(files)} files")


def validate_shell_syntax() -> None:
    files = [
        path
        for path in iter_files([ROOT / "src", ROOT / "tools"])
        if path.suffix in {".sh", ".bash"}
    ]
    for path in files:
        subprocess.run(["bash", "-n", str(path)], check=True)
    print(f"PASS shell syntax: {len(files)} files")


def validate_embedded_stage02_python() -> None:
    path = ROOT / "src" / "pipeline" / "02_preprocessing" / "run_stage.sh"
    text = path.read_text(encoding="utf-8")
    marker = "python - <<'PY'\n"
    start = text.index(marker) + len(marker)
    end = text.index("\nPY\n", start)
    compile(text[start:end], "embedded_stage02_launcher.py", "exec")
    print("PASS embedded Stage 02 Python")


def validate_repository_hygiene() -> None:
    bad: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        if path.is_dir() and path.name in FORBIDDEN_DIR_NAMES:
            bad.append(str(path.relative_to(ROOT)) + "/")
        elif path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad.append(str(path.relative_to(ROOT)))
    if bad:
        fail("forbidden generated/binary artifacts: " + ", ".join(sorted(bad)))
    local_config = ROOT / "configs" / "paths.local.env"
    if local_config.exists():
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(local_config.relative_to(ROOT))],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", str(local_config.relative_to(ROOT))],
            cwd=ROOT,
            check=False,
        ).returncode == 0
        if tracked or not ignored:
            fail("configs/paths.local.env must be untracked and ignored")
    print("PASS repository hygiene")


def validate_active_paths_and_credentials() -> None:
    private_hits: list[str] = []
    credential_hits: list[str] = []
    for path in iter_files(ACTIVE_SCAN_ROOTS):
        if path == ROOT / "configs" / "paths.local.env":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".gitignore":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if PRIVATE_PATH_RE.search(line):
                private_hits.append(f"{path.relative_to(ROOT)}:{line_number}")
            if CREDENTIAL_RE.search(line):
                credential_hits.append(f"{path.relative_to(ROOT)}:{line_number}")
    if private_hits:
        fail("active private path matches: " + ", ".join(private_hits[:20]))
    if credential_hits:
        fail("credential-pattern matches: " + ", ".join(credential_hits[:20]))
    print("PASS active path and credential scans")


def validate_json_files() -> None:
    files = sorted((ROOT / "results").rglob("*.json"))
    for path in files:
        with path.open(encoding="utf-8") as handle:
            json.load(handle)
    print(f"PASS result JSON parsing: {len(files)} files")


def validate_locked_formula_identity() -> None:
    module_path = ROOT / "src" / "relation_scoring" / "locked_formula_reference.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    assignments: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                try:
                    assignments[target.id] = ast.literal_eval(node.value)
                except Exception:
                    pass
    expected = {
        "FORMULA_NAME": "BOTH_STRONG_B020_G010",
        "YES_COEFFICIENT": 0.20,
        "NO_COEFFICIENT": 0.10,
    }
    for key, value in expected.items():
        if assignments.get(key) != value:
            fail(f"locked reference constant changed: {key}={assignments.get(key)!r}")

    shell_text = (
        ROOT
        / "src"
        / "relation_scoring"
        / "stage08r12f_locked_b020_g010_universal_rawonly.sh"
    ).read_text(encoding="utf-8")
    required_fragments = [
        "BOTH_STRONG_B020_G010",
        "0.20*C_yes*scale",
        "0.10*C_no*scale",
        "max(0, A_i^M - B_i^M)",
        "Excludes fid_geom and fid_depth completely",
    ]
    missing = [fragment for fragment in required_fragments if fragment not in shell_text]
    if missing:
        fail("locked Stage 08R12 source identity changed: " + ", ".join(missing))
    print("PASS locked formula identity")


def validate_unit_tests() -> None:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        fail("unit tests failed")
    print(f"PASS unit tests: {result.testsRun}")


def cleanup_caches() -> None:
    for directory in sorted(ROOT.rglob("__pycache__"), reverse=True):
        if directory.is_dir():
            for child in directory.iterdir():
                child.unlink()
            directory.rmdir()


def main() -> int:
    try:
        validate_required_paths()
        validate_python_syntax()
        validate_shell_syntax()
        validate_embedded_stage02_python()
        cleanup_caches()
        validate_repository_hygiene()
        validate_active_paths_and_credentials()
        validate_json_files()
        validate_locked_formula_identity()
        validate_unit_tests()
        cleanup_caches()
    except Exception as exc:
        cleanup_caches()
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: repository validation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
