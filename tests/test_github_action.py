# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The composite GitHub Action in action/ (issue #255): inputs, pinned versions and the job summary."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("action_summary", ROOT / "action" / "summary.py")
summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summary)


def _yaml(path: Path) -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text())


def test_inputs_are_documented_and_actions_pinned():
    act = _yaml(ROOT / "action" / "action.yml")
    assert act["runs"]["using"] == "composite"
    assert act["inputs"]["world-model"]["required"] is True
    assert act["inputs"]["track"]["default"] == "quick"
    readme = (ROOT / "action" / "README.md").read_text()
    for name, spec in act["inputs"].items():
        assert spec.get("description"), name
        assert f"`{name}`" in readme, f"input {name} is not in action/README.md"
    for step in act["runs"]["steps"]:
        if "uses" in step:   # third-party actions pinned to a full commit
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_selftest_workflow_uses_the_local_action_with_the_oracle():
    wf = _yaml(ROOT / ".github" / "workflows" / "action-selftest.yml")
    steps = wf["jobs"]["selftest"]["steps"]
    run = next(s for s in steps if s.get("uses") == "./action")
    assert run["with"]["world-model"] == "oracle" and wf["jobs"]["selftest"]["runs-on"] == "ubuntu-latest"


def test_summary_table_and_outputs(tmp_path, monkeypatch):
    res = {"summary": {"world_model": "oracle_physics", "env_id": "ModoPushT-v0", "track": "quick", "n_policies": 5,
                       "seeds": 2, "spearman": 0.9, "mmrv": 0.01, "modo_version": "0.9.0", "mujoco_version": "4.2.0",
                       "core": {"spearman": float("nan"), "physics_episode_equivalent": {"pee": None,
                                                                                         "pee_lower_bound": 8}},
                       "verdicts": {"kappa": None}}}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(res))
    out, step = tmp_path / "out", tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step))
    assert summary.main([str(f)]) == 0
    text = step.read_text()
    assert "| Spearman (all policies) | 0.900 |" in text and "more than 8" in text and "| Episode verdict kappa | n/a |" in text
    assert out.read_text() == "spearman=0.9000\nmmrv=0.0100\n"
