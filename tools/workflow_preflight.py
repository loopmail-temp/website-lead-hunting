#!/usr/bin/env python3
"""Manifest-driven preflight checks for repository workflows.

The checker is intentionally read-only: it validates local prerequisites and
writes a JSON report, but never dispatches workflows or mutates repository data.
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    base = root.resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"Path escapes repository root: {relative}")
    return candidate


def run_preflight(root: Path, manifest_path: Path, profile: str | None = None) -> dict[str, Any]:
    root = root.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profiles = manifest.get("profiles", {})
    selected = profile or manifest.get("default_profile")
    if selected not in profiles:
        raise ValueError(f"Unknown preflight profile: {selected!r}")
    config = profiles[selected]
    checks: list[Check] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append(Check(name, "pass" if ok else "fail", detail))

    expected_repo = config.get("repository")
    actual_repo = os.environ.get("GITHUB_REPOSITORY")
    if expected_repo:
        record(
            "repository_identity",
            actual_repo in (None, expected_repo),
            f"expected={expected_repo}; actual={actual_repo or 'local/unset'}",
        )

    expected_ref = config.get("ref")
    actual_ref = os.environ.get("GITHUB_REF_NAME")
    if expected_ref:
        record(
            "branch_identity",
            actual_ref in (None, expected_ref),
            f"expected={expected_ref}; actual={actual_ref or 'local/unset'}",
        )

    for relative in config.get("required_paths", []):
        try:
            path = _inside(root, relative)
            record(f"path:{relative}", path.exists(), "present" if path.exists() else "missing")
        except ValueError as exc:
            record(f"path:{relative}", False, str(exc))

    for relative in config.get("json_files", []):
        try:
            path = _inside(root, relative)
            if not path.is_file():
                record(f"json:{relative}", False, "file missing")
                continue
            json.loads(path.read_text(encoding="utf-8"))
            record(f"json:{relative}", True, "valid JSON")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            record(f"json:{relative}", False, str(exc))

    for relative in config.get("python_compile", []):
        try:
            path = _inside(root, relative)
            if not path.is_file():
                record(f"compile:{relative}", False, "file missing")
                continue
            py_compile.compile(str(path), doraise=True)
            record(f"compile:{relative}", True, "compiled")
        except (OSError, py_compile.PyCompileError, ValueError) as exc:
            record(f"compile:{relative}", False, str(exc))

    test_files = config.get("test_files", [])
    if test_files:
        existing = []
        for relative in test_files:
            try:
                path = _inside(root, relative)
                if path.is_file():
                    existing.append(str(path))
                else:
                    record(f"test_file:{relative}", False, "file missing")
            except ValueError as exc:
                record(f"test_file:{relative}", False, str(exc))
        if existing and len(existing) == len(test_files):
            command = [sys.executable, "-m", "pytest", "-q", *existing]
            test_env = os.environ.copy()\n            tools_path = str(root / "tools")\n            existing_pythonpath = test_env.get("PYTHONPATH", "")\n            test_env["PYTHONPATH"] = tools_path + (os.pathsep + existing_pythonpath if existing_pythonpath else "")\n            completed = subprocess.run(command, cwd=root, env=test_env, text=True, capture_output=True, check=False)
            detail = (completed.stdout + completed.stderr).strip()[-6000:]
            record("targeted_tests", completed.returncode == 0, detail or f"exit={completed.returncode}")

    failed = sum(item.status == "fail" for item in checks)
    return {
        "schema_version": 1,
        "profile": selected,
        "decision": "blocked" if failed else "ready",
        "summary": {"passed": len(checks) - failed, "failed": failed, "total": len(checks)},
        "checks": [asdict(item) for item in checks],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("config/workflow-preflight.json"))
    parser.add_argument("--profile")
    parser.add_argument("--report", type=Path, default=Path("workflow-preflight-report.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else root / args.manifest
    report = args.report if args.report.is_absolute() else root / args.report
    try:
        result = run_preflight(root, manifest, args.profile)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        result = {
            "schema_version": 1,
            "profile": args.profile,
            "decision": "blocked",
            "summary": {"passed": 0, "failed": 1, "total": 1},
            "checks": [{"name": "preflight_configuration", "status": "fail", "detail": str(exc)}],
        }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["decision"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
