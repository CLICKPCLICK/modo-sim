# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PETS-style state ensemble baseline (issue #118), on a tiny local fixture."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural import ensemble_dynamics as ed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("ens")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "30", "--workers", "1",
                        "--out", str(d / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_ensemble_dynamics.py"), "--data",
                        str(d / "data"), "--out", str(d / "ens.pt"), "--members", "3", "--steps", "200",
                        "--batch", "32"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return d / "ens.pt"


def test_training_runs_and_learns(ckpt):
    st = torch.load(ckpt, weights_only=False)
    assert st["members"] == 3 and np.mean(st["losses"][-20:]) < np.mean(st["losses"][:20])


def test_adapter_passes_check_and_reports_uncertainty(ckpt, monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.setenv("MODO_ENSEMBLE_CKPT", str(ckpt))
    rep = check("modo_sim.neural.ensemble_dynamics:EnsembleDynamicsWM", episodes=2, steps=8)
    assert rep["ok"], rep
    wm = ed.EnsembleDynamicsWM(ckpt)
    assert not wm.privileged
    import gymnasium as gym

    env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
    obs, _ = env.reset(seed=200000)
    env.close()
    wm.reset(np.stack([obs["rgb"], obs["rgb"]]), np.zeros((1, 2), np.float32))
    p = wm.step(np.array([0.5, 0.2], np.float32))
    assert p.shape == (6,) and wm.last_uncertainty > 0


def test_batch_and_single_give_the_same_results(ckpt, monkeypatch):
    from modo_sim.bench.fidelity import run_benchmark

    monkeypatch.setenv("MODO_ENSEMBLE_CKPT", str(ckpt))
    kw = dict(seeds=2, horizon=8, bootstrap=0)
    spec = "modo_sim.neural.ensemble_dynamics:EnsembleDynamicsWM"
    a, b = run_benchmark(spec, batch=False, **kw), run_benchmark(spec, batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        assert x["wm_final_coverage_per_seed"] == y["wm_final_coverage_per_seed"]
