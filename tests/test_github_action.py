# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The composite GitHub Action in action/ (issue #255): inputs, pinned versions and the job summary."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import sys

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


def test_no_expression_is_pasted_into_a_shell_script():
    """GitHub expands ${{ ... }} before bash parses the script, so an input pasted into `run:` is shell source
    (command injection). Every input must reach a script through `env:` instead."""
    act = _yaml(ROOT / "action" / "action.yml")
    for step in act["runs"]["steps"]:
        assert "${{" not in step.get("run", ""), f"expression inside run: of step {step.get('name')!r}"


def _step_script(name: str) -> str:
    act = _yaml(ROOT / "action" / "action.yml")
    return next(s["run"] for s in act["runs"]["steps"] if s.get("name") == name)


@pytest.mark.parametrize("spec", ["pkg; touch {m}", "pkg && touch {m}", "$(touch {m})", "`touch {m}`",
                                  "pkg | touch {m}", "pkg\ntouch {m}"])
def test_install_input_cannot_run_commands(tmp_path, spec):
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if bash is None or sys.platform == "win32":
        # On Windows, bash.exe is often only the WSL launcher, and the test's POSIX stub needs /bin/sh (issue #180).
        pytest.skip("POSIX bash not available")
    marker = tmp_path / "pwned"
    stub = tmp_path / "bin"
    stub.mkdir()
    log = tmp_path / "pip_args"
    (stub / "python").write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> "{log}"; done\n')
    (stub / "python").chmod(0o755)
    env = {"PATH": f"{stub}:/usr/bin:/bin", "INSTALL_SPEC": spec.format(m=marker)}
    subprocess.run([bash, "-e", "-c", _step_script("Install the world model")], env=env, cwd=tmp_path, check=True)
    assert not marker.exists(), "the install input ran a command"
    assert log.read_text().splitlines()[:3] == ["-m", "pip", "install"]


def test_install_input_keeps_several_pip_arguments(tmp_path):
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if bash is None or sys.platform == "win32":
        # On Windows, bash.exe is often only the WSL launcher, and the test's POSIX stub needs /bin/sh (issue #180).
        pytest.skip("POSIX bash not available")
    stub = tmp_path / "bin"
    stub.mkdir()
    log = tmp_path / "pip_args"
    (stub / "python").write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> "{log}"; done\n')
    (stub / "python").chmod(0o755)
    (tmp_path / "x.m").write_text("")   # would match the glob .[models] if globbing were on
    env = {"PATH": f"{stub}:/usr/bin:/bin", "INSTALL_SPEC": "-e .[models]"}
    subprocess.run([bash, "-e", "-c", _step_script("Install the world model")], env=env, cwd=tmp_path, check=True)
    assert log.read_text().splitlines() == ["-m", "pip", "install", "-e", ".[models]"]


def test_pee_text_matches_the_package_and_shows_the_interval():
    from modo_sim.bench.metrics import pee_text
    cases = [{}, {"pee": 8, "pee_lower_bound": 40},
             {"pee": 8, "pee_lower_bound": 40, "pee_ci95": [3, None], "crossing_probability": 0.91},
             {"pee": None, "pee_lower_bound": 40, "pee_ci95": [None, None], "crossing_probability": 0.2}]
    for c in cases:
        assert summary.pee_text(c) == pee_text(c)
    assert pee_text(cases[2]) == "about 8 (95% interval 3 to more than 40, reached in 91% of resamples)"
    assert pee_text(cases[3]) == "more than 40 (95% interval more than 40, reached in 20% of resamples)"
