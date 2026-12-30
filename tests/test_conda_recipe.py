# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The conda recipe draft (issue #488) stays in step with pyproject.toml."""

from __future__ import annotations

from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe" / "meta.yaml"
WORKFLOW = ROOT / ".github" / "workflows" / "conda-recipe.yml"


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _run_requirements(text: str) -> dict[str, str]:
    block = text.split("  run:\n", 1)[1].split("\n\n", 1)[0]
    out = {}
    for line in block.splitlines():
        m = re.match(r"\s*- ([A-Za-z0-9_.-]+)\s*(.*)$", line)
        if m and m.group(1) != "python":
            out[m.group(1).lower()] = m.group(2).replace(" ", "")
    return out


def test_recipe_version_matches_pyproject():
    m = re.search(r'{% set version = "([^"]+)" %}', RECIPE.read_text(encoding="utf-8"))
    assert m and m.group(1) == _pyproject()["project"]["version"]


def test_recipe_run_requirements_match_core_dependencies():
    deps = {}
    for d in _pyproject()["project"]["dependencies"]:
        m = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)$", d)
        assert m
        deps[m.group(1).lower()] = m.group(2).replace(" ", "")
    assert _run_requirements(RECIPE.read_text(encoding="utf-8")) == deps


def test_recipe_entry_point_matches_pyproject():
    scripts = _pyproject()["project"]["scripts"]
    text = RECIPE.read_text(encoding="utf-8")
    for name, target in scripts.items():
        assert f"- {name} = {target}" in text


def test_workflow_never_uploads():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "--no-anaconda-upload" in text
    for word in ("anaconda upload", "ANACONDA_API_TOKEN", "secrets."):
        assert word not in text
