# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval imports package.module:Class world models from the working folder (issue #109)."""

import json
import subprocess
import sys
import textwrap

import pytest

from modo_sim import cli
from modo_sim.bench.world_model_api import load_world_model

MODEL = textwrap.dedent('''
    import numpy as np

    class StillWorld:
        """Nothing moves: returns the context poses read from the true state (allowed for this test)."""
        name = "still"
        context = 1
        privileged = True

        def reset(self, frames, actions, states=None):
            s = np.asarray(states, np.float64)
            self.p = np.concatenate([s[-1, 0:2], s[-1, 4:6], s[-1, 6:8]])
            return np.concatenate([s[:, 0:2], s[:, 4:6], s[:, 6:8]], 1)

        def step(self, action):
            return self.p.copy()
''')


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    (tmp_path / "mypkg").mkdir()
    (tmp_path / "mypkg" / "still_world.py").write_text(MODEL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    for name in [m for m in sys.modules if m == "mypkg" or m.startswith("mypkg.")]:
        monkeypatch.delitem(sys.modules, name)
    return tmp_path


def test_loads_from_the_working_folder_without_keeping_it_on_the_path(model_folder):
    before = list(sys.path)
    wm = load_world_model("mypkg.still_world:StillWorld")
    assert wm.name == "still" and sys.path == before


def test_missing_module_still_fails_clearly(model_folder):
    with pytest.raises(ModuleNotFoundError, match="nosuchpkg"):
        load_world_model("nosuchpkg.model:Thing")


TINY = {"steps": (), "expert_eps": (), "seeds": 1, "horizon": 10, "about": "random + hold, 10 steps (test)"}
ARGS = ["--world-model", "mypkg.still_world:StillWorld", "--env-id", "ModoPushL-v0", "--track", "quick",
        "--workers", "1", "--skip-check", "--gt-cache", "gt", "--out", "r.json"]


def test_cli_main_scores_a_model_from_the_working_folder(model_folder, monkeypatch):
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", str(model_folder))])
    monkeypatch.setitem(cli.PLANNER_TRACKS, "quick", TINY)
    assert cli.main(ARGS) == 0
    assert [p["policy"] for p in json.loads((model_folder / "r.json").read_text())["policies"]] == ["random", "hold"]


def test_isolated_interpreter_like_the_console_script(model_folder):
    # python -I leaves the working folder off sys.path, as the modo-eval console script does
    code = (f"import sys; from modo_sim import cli; cli.PLANNER_TRACKS['quick'] = {TINY!r}; "
            f"assert '' not in sys.path; sys.exit(cli.main({ARGS!r}))")
    env = {k: v for k, v in __import__("os").environ.items()}
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=model_folder, capture_output=True, text=True,
                       timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(json.loads((model_folder / "r.json").read_text())["policies"]) == 2
