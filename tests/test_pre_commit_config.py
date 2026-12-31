# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The pre-commit hooks (issue #486) use the same tool versions as CI and never rewrite stored results."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


def _rev(repo: str) -> str:
    m = re.search(rf"repo: https://github\.com/{re.escape(repo)}\n\s+rev: v?(\S+)", CONFIG)
    assert m, f"{repo} missing from .pre-commit-config.yaml"
    return m.group(1)


def _ci_pin(package: str) -> set[str]:
    pins = set(re.findall(rf"{re.escape(package)}==([0-9][0-9.]*)", CI))
    if package == "ruff":   # the lint job pins ruff-action's version input
        pins |= set(re.findall(r'ruff-action@\S+.*\n\s+with:\n\s+version: "([0-9.]+)"', CI))
    assert pins, f"no {package}==X pin in tests.yml"
    return pins


def test_ruff_matches_ci():
    assert _ci_pin("ruff") == {_rev("astral-sh/ruff-pre-commit")}


def test_codespell_matches_ci():
    assert _ci_pin("codespell") == {_rev("codespell-project/codespell")}


def test_hooks_that_edit_files_skip_research():
    """Only trailing-whitespace rewrites files; it must exclude research/ and data files."""
    block = CONFIG.split("- id: trailing-whitespace", 1)[1].split("- id:", 1)[0]
    exclude = re.search(r"exclude: (\S+)", block)
    assert exclude and exclude.group(1).startswith("^research/") and "json" in exclude.group(1)
    for fixer in ("end-of-file-fixer", "mixed-line-ending", "ruff-format", "id: ruff\n", "--fix"):
        assert fixer not in CONFIG, f"{fixer} would rewrite files"


def test_local_hooks_point_at_existing_tools():
    assert "entry: python scripts/check_doc_references.py" in CONFIG
    assert (ROOT / "scripts" / "check_doc_references.py").is_file()
    assert "entry: mypy" in CONFIG and "[tool.mypy]" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_nbstripout_only_touches_teaching_notebooks():
    """Run-record notebooks under research/ keep their outputs: they are the record of a run (issue #170)."""
    block = CONFIG.split("id: nbstripout", 1)[1].split("- repo:", 1)[0]
    assert re.search(r"files: \^notebooks/", block)
    assert "--keep-id" in block
