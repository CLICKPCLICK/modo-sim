# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Python 3.14 in CI (issue #269): an allowed-to-fail matrix entry and the package classifier."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"


def _test_job() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["test"]


def test_supported_versions_stay_required():
    job = _test_job()
    assert job["strategy"]["matrix"]["python-version"] == ["3.10", "3.11", "3.12", "3.13"]


def test_python_314_entry_is_allowed_to_fail():
    job = _test_job()
    include = job["strategy"]["matrix"]["include"]
    assert {"python-version": "3.14", "experimental": True} in include
    # Only the experimental entry may fail without failing the run.
    assert job["continue-on-error"] == "${{ matrix.experimental == true }}"


def test_classifier_lists_314():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    classifiers = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["classifiers"]
    assert "Programming Language :: Python :: 3.14" in classifiers
