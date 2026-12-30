# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval imports package.module:Class world models from the working folder (issue #109)."""

import json
import subprocess
import sys
import textwrap

import pytest

from modo_sim import cli
from modo_sim.bench import hub, world_model_api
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


def test_frames_wraps_a_predictor_from_the_working_folder(model_folder):
    wm = load_world_model("frames:mypkg.still_world:StillWorld")
    assert isinstance(wm, world_model_api.FrameModel)
    assert wm.name == "frames:still" and wm.context == 1


def test_local_and_hub_checkpoints_reach_the_same_loader(tmp_path, monkeypatch):
    path = tmp_path / "wm.pt"
    path.touch()
    monkeypatch.setattr(hub, "download", lambda spec: path)
    monkeypatch.setattr(world_model_api, "ModoWorldModelV0", lambda spec, device: (spec, device))
    for spec in (str(path), "hf://owner/repo/wm.pt"):
        assert load_world_model(spec, device="cpu") == (str(path), "cpu")


def test_missing_checkpoint_names_the_expected_file(tmp_path):
    path = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match=r"missing\.pt.*checkpoint file"):
        load_world_model(str(path))


def test_checkpoint_directory_requires_a_file(tmp_path):
    path = tmp_path / "checkpoints.pt"
    path.mkdir()
    with pytest.raises(ValueError, match=r"checkpoints\.pt.*directory.*checkpoint file"):
        load_world_model(str(path))


@pytest.mark.parametrize("spec", [".model:Example", "mypkg:", "frames:predictor"])
def test_malformed_import_shows_the_expected_form(spec):
    with pytest.raises(ValueError, match="module:Class"):
        load_world_model(spec)


def test_missing_module_still_fails_clearly(model_folder):
    before = list(sys.path)
    with pytest.raises(ValueError, match=r"import.*nosuchpkg\.model.*module:Class") as error:
        load_world_model("nosuchpkg.model:Thing")
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert sys.path == before


@pytest.mark.parametrize("prefix", ["", "frames:"])
def test_missing_class_names_module_and_class(model_folder, prefix):
    with pytest.raises(ValueError, match=r"mypkg\.still_world.*Missing.*module:Class"):
        load_world_model(f"{prefix}mypkg.still_world:Missing")


def test_missing_model_methods_list_the_required_interface(model_folder):
    (model_folder / "mypkg" / "incomplete.py").write_text("class Incomplete:\n    pass\n")
    with pytest.raises(ValueError, match=r"Incomplete.*reset\(\).*step\(\).*context.*name"):
        load_world_model("mypkg.incomplete:Incomplete")


def test_model_constructor_errors_are_not_reported_as_missing_classes(model_folder):
    (model_folder / "mypkg" / "broken.py").write_text(
        "class Broken:\n    def __init__(self):\n        raise AttributeError('missing setting')\n"
    )
    with pytest.raises(AttributeError, match="missing setting"):
        load_world_model("mypkg.broken:Broken")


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
