# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The container-image workflow (issue #268): its triggers and its push guard."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "container.yml"


def _load() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text())


def test_triggers():
    wf = _load()
    on = wf[True]  # YAML reads the key "on" as True
    assert on["release"]["types"] == ["published"]
    assert on["push"]["tags"] == ["container-test-*"]
    assert "workflow_dispatch" in on


def test_push_only_for_releases_and_when_enabled():
    steps = _load()["jobs"]["image"]["steps"]
    push = next(s for s in steps if s.get("id") == "push")
    assert "steps.tag.outputs.release == 'true'" in push["if"]
    assert "vars.PUBLISH_CONTAINER == 'true'" in push["if"]
    assert 'docker push "$IMAGE:$TAG"' in push["run"]
    assert _load()["env"]["IMAGE"] == "ghcr.io/clickpclick/modo-sim"
    # the image is built from the repository's Dockerfile and tested before anything is pushed
    names = [s.get("name") for s in steps]
    assert names.index("Build image") < names.index("Smoke test in the image") < names.index(
        "Push to ghcr.io and record the digest")


def test_test_tags_never_push():
    tag_step = next(s for s in _load()["jobs"]["image"]["steps"] if s.get("id") == "tag")
    assert 'echo "release=false"' in tag_step["run"]
