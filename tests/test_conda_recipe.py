# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The conda recipe (issue #488) stays in step with pyproject.toml, and the staged-recipes copy is right."""

from __future__ import annotations

from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe" / "recipe.yaml"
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
    m = re.search(r'^  version: "([^"]+)"$', RECIPE.read_text(encoding="utf-8"), re.M)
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


def test_recipe_is_v1_format():
    text = RECIPE.read_text(encoding="utf-8")
    assert "schema_version: 1" in text and "{%" not in text and "pip_check: true" in text
    assert not (ROOT / "recipe" / "meta.yaml").exists()


def test_workflow_never_uploads():
    text = WORKFLOW.read_text(encoding="utf-8")
    for word in ("anaconda upload", "ANACONDA_API_TOKEN", "secrets.", "rattler-build upload", "upload "):
        assert word not in text
    for os_name in ("ubuntu-latest", "windows-latest", "macos-latest"):
        assert os_name in text


def _staged_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("conda_forge_recipe", ROOT / "scripts" / "conda_forge_recipe.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_staged_recipe_swaps_only_the_source():
    mod = _staged_module()
    text = RECIPE.read_text(encoding="utf-8")
    out = mod.staged_recipe(text, "a" * 64)
    assert "path: .." not in out
    assert "url: https://pypi.org/packages/source/m/modo-sim/modo_sim-${{ version }}.tar.gz" in out
    assert "sha256: " + "a" * 64 in out
    body = lambda t: [ln for ln in t.splitlines() if not ln.startswith("#") and "path: .." not in ln and "url:" not in ln and "sha256:" not in ln]  # noqa: E731
    assert body(out) == body(text)


def test_staged_recipe_keeps_only_published_entry_points():
    mod = _staged_module()
    out = mod.keep_scripts(RECIPE.read_text(encoding="utf-8"), {"modo-eval"})
    assert "modo-eval = modo_sim.cli:main" in out and "modo-eval list" in out
    assert "modo-calibrate" not in out


def test_staged_recipe_rejects_a_bad_hash():
    import pytest

    with pytest.raises(SystemExit):
        _staged_module().staged_recipe(RECIPE.read_text(encoding="utf-8"), "not-a-hash")
