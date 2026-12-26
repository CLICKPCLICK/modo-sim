# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] state-context track (issue #254): state-based models get the true context states."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench.world_model_api import StateContext, load_world_model
from modo_sim.cli import TRACKS, main as cli_main, state_spec

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("state_model_template", ROOT / "examples" / "state_model_template.py")
tmpl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tmpl)


@pytest.fixture(scope="module")
def ensemble_ckpt(tmp_path_factory):
    pytest.importorskip("torch")
    d = tmp_path_factory.mktemp("ens")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "30", "--workers", "1",
                        "--out", str(d / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_ensemble_dynamics.py"), "--data",
                        str(d / "data"), "--out", str(d / "ens.pt"), "--members", "3", "--steps", "100",
                        "--batch", "32"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return d / "ens.pt"


def test_wrapper_hands_over_states_and_labels_the_model():
    wm = StateContext(tmpl.ConstantVelocityModel())
    assert wm.privileged and wm.name == "constant_velocity_state_model+state_context" and wm.context == 2
    states = np.zeros((2, 11), np.float32)
    states[:, 6] = 1.0
    states[:, 8] = 0.1   # block moving in +x
    poses = wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32), states)
    assert poses.shape == (2, 6)
    p = wm.step(np.array([1.0, 0.0], np.float32))
    assert p[0] == pytest.approx(0.02) and p[2] == pytest.approx(0.1 * 0.02)
    with pytest.raises(ValueError):
        wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2), np.float32), None)


def test_image_models_are_refused_and_privileged_models_still_refused(monkeypatch):
    class ImageModel:
        name, context = "img", 2

    with pytest.raises(ValueError):
        StateContext(ImageModel())
    # the inner model is loaded by the usual rules: an outside model may not declare privileged=True
    monkeypatch.delenv("MODO_ALLOW_PRIVILEGED", raising=False)
    mod = type(sys)("priv_mod_for_state_test")

    class Priv:
        name, context, privileged, state_context = "p", 2, True, True

        def reset(self, *a):
            return None

        def step(self, a):
            return None

    mod.Priv = Priv
    monkeypatch.setitem(sys.modules, "priv_mod_for_state_test", mod)
    with pytest.raises(PermissionError):
        load_world_model("state:priv_mod_for_state_test:Priv")


def test_state_spec_and_tracks():
    assert state_spec("my.mod:M") == "state:my.mod:M"
    assert state_spec("state:my.mod:M") == "state:my.mod:M"
    assert state_spec("oracle") == "oracle" and state_spec("frozen") == "frozen"
    assert TRACKS["quick-state"]["state"] and TRACKS["mixed-state"]["state"]
    assert "[EXPERIMENTAL]" in TRACKS["mixed-state"]["about"]
    # the image tracks are unchanged
    assert "state" not in TRACKS["mixed"] and TRACKS["mixed"]["seeds"] == 30


def test_kit_model_is_refused_on_a_state_track():
    with pytest.raises(SystemExit):
        cli_main(["--world-model", "kit", "--track", "quick-state", "--dry-run"])


def test_ensemble_runs_end_to_end_on_the_state_track(ensemble_ckpt, monkeypatch):
    from modo_sim.bench.check import check
    from modo_sim.bench.fidelity import run_benchmark

    monkeypatch.setenv("MODO_ENSEMBLE_CKPT", str(ensemble_ckpt))
    spec = "state:modo_sim.bench.state_models:EnsembleStateWM"
    assert check(spec, episodes=1, steps=6)["ok"]
    res = run_benchmark(spec, expert_eps=(0.0,), seeds=2, horizon=10, bootstrap=0)
    s = res["summary"]
    assert s["world_model"] == "ensemble_dynamics_state+state_context" and s["n_policies"] == 3
    assert all(len(r["wm_final_coverage_per_seed"]) == 2 for r in res["policies"])


def test_oracle_runs_on_the_state_track_settings():
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark(state_spec("oracle"), expert_eps=(0.0,), seeds=1, horizon=10, bootstrap=0)
    assert res["summary"]["world_model"].startswith("oracle")
