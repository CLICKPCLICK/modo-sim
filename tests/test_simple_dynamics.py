# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ridge and k-NN state dynamics (issue #431), on synthetic data and a tiny local dataset."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from modo_sim.neural import simple_dynamics as sd

ROOT = Path(__file__).resolve().parents[1]


def _states(n, rng):
    S = rng.normal(size=(n, 11))
    yaw = rng.uniform(-np.pi, np.pi, n)
    S[:, 6], S[:, 7] = np.cos(yaw), np.sin(yaw)
    return S


@pytest.mark.parametrize("features", sd.FEATURES)
def test_targets_and_apply_are_inverse(features):
    rng = np.random.default_rng(0)
    S, S1 = _states(50, rng), _states(50, rng)
    np.testing.assert_allclose(sd.apply(S, sd.targets(S, S1, features), features), S1, atol=1e-9)


def test_block_features_do_not_depend_on_where_the_block_is_or_how_it_is_turned():
    rng = np.random.default_rng(1)
    S, A = _states(20, rng), rng.uniform(-1, 1, (20, 2))
    S1 = S + 0.01 * rng.normal(size=S.shape)
    S1[:, 6:8] /= np.hypot(S1[:, 6], S1[:, 7])[:, None]

    def move(X, th, shift):    # rotate the whole scene by th about the origin, then shift it
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        Y = X.copy()
        for i in (0, 4):
            Y[:, i:i + 2] = X[:, i:i + 2] @ R.T + shift
        for i in (2, 8):
            Y[:, i:i + 2] = X[:, i:i + 2] @ R.T
        yaw = np.arctan2(X[:, 7], X[:, 6]) + th
        Y[:, 6], Y[:, 7] = np.cos(yaw), np.sin(yaw)
        return Y

    th, shift = 0.7, np.array([0.1, -0.2])
    c, s = np.cos(th), np.sin(th)
    A2 = A @ np.array([[c, -s], [s, c]]).T
    np.testing.assert_allclose(sd.inputs(move(S, th, shift), A2, "block"), sd.inputs(S, A, "block"), atol=1e-9)
    np.testing.assert_allclose(sd.targets(move(S, th, shift), move(S1, th, shift), "block"),
                               sd.targets(S, S1, "block"), atol=1e-9)


def test_ridge_recovers_a_linear_system_and_knn_with_k1_memorises():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 13))
    W = rng.normal(size=(13, 11))
    Y = X @ W + 0.5
    ridge = sd.fit(X, Y, "ridge", "raw", alpha=0.0)
    np.testing.assert_allclose(sd.predict(ridge, X[:10]), Y[:10], atol=1e-8)
    knn = sd.fit(X, Y, "knn", "raw", k=1)
    np.testing.assert_allclose(sd.predict(knn, X[:300], chunk=64), Y[:300], atol=1e-5)
    knn_all = sd.fit(X[:5], Y[:5], "knn", "raw", k=5)
    np.testing.assert_allclose(sd.predict(knn_all, X[:2]), np.repeat(Y[:5].mean(0, keepdims=True), 2, 0),
                               atol=1e-5)


def test_fit_refuses_bad_settings():
    X, Y = np.zeros((4, 13)), np.zeros((4, 11))
    with pytest.raises(ValueError, match="model"):
        sd.fit(X, Y, "mlp", "raw")
    with pytest.raises(ValueError, match="features"):
        sd.fit(X, Y, "ridge", "polar")
    with pytest.raises(ValueError, match="k must"):
        sd.fit(X, Y, "knn", "raw", k=5)
    with pytest.raises(ValueError, match="non-finite"):
        sd.fit(np.full((4, 13), np.nan), Y, "ridge", "raw")
    with pytest.raises(ValueError, match="same"):
        sd.fit(X, Y[:3], "ridge", "raw")


def test_checkpoint_round_trip_and_rejects_foreign_files(tmp_path):
    rng = np.random.default_rng(3)
    params = sd.fit(rng.normal(size=(30, 9)), rng.normal(size=(30, 10)), "knn", "block", k=3,
                    max_transitions=20)
    sd.save(params, tmp_path / "m.npz")
    back = sd.load(tmp_path / "m.npz")
    assert int(back["n_transitions"]) == 20 and str(back["model"]) == "knn"
    np.testing.assert_array_equal(back["X"], params["X"])
    np.savez(tmp_path / "other.npz", W=np.zeros(3))
    with pytest.raises(ValueError, match="not a checkpoint"):
        sd.load(tmp_path / "other.npz")


def test_adapter_needs_a_checkpoint(monkeypatch):
    monkeypatch.delenv(sd.CKPT_ENV, raising=False)
    with pytest.raises(RuntimeError, match=sd.CKPT_ENV):
        sd.SimpleDynamicsWM()


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    d = tmp_path_factory.mktemp("simple")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "4", "--first-seed", "0", "--max-steps", "30", "--workers", "1",
                        "--out", str(d / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    out = {}
    for model in sd.MODELS:
        out[model] = d / f"{model}.npz"
        r = subprocess.run([sys.executable, str(ROOT / "training" / "train_simple_dynamics.py"), "--model", model,
                            "--features", "block", "--k", "4", "--data", str(d / "data"), "--out", str(out[model]),
                            "--val-fraction", "0.25"], capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-1500:]
    return out


@pytest.mark.parametrize("model", sd.MODELS)
def test_training_script_reports_held_out_error(ckpts, model):
    rep = json.loads(Path(str(ckpts[model]) + ".json").read_text())
    assert rep["model"] == model and rep["train_episodes"] == 3 and rep["val_episodes"] == 1
    assert np.isfinite(rep["val_one_step"]["block_cm"]) and rep["val_one_step"]["n_transitions"] == 30


@pytest.mark.parametrize("model", sd.MODELS)
def test_adapter_passes_check(ckpts, model, monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.setenv(sd.CKPT_ENV, str(ckpts[model]))
    rep = check("modo_sim.neural.simple_dynamics:SimpleDynamicsWM", episodes=2, steps=8)
    assert rep["ok"], rep
    wm = sd.SimpleDynamicsWM()
    assert not wm.privileged and wm.name == f"{model}_dynamics_block"
    twin = copy.deepcopy(wm)
    assert twin.params is wm.params      # copies share the fitted arrays


def test_batch_and_single_give_the_same_results(ckpts, monkeypatch):
    from modo_sim.bench.fidelity import run_benchmark

    monkeypatch.setenv(sd.CKPT_ENV, str(ckpts["knn"]))
    kw = dict(seeds=2, horizon=8, bootstrap=0)
    spec = "modo_sim.neural.simple_dynamics:SimpleDynamicsWM"
    a, b = run_benchmark(spec, batch=False, **kw), run_benchmark(spec, batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        assert x["wm_final_coverage_per_seed"] == y["wm_final_coverage_per_seed"]


def test_state_adapter_starts_from_the_true_state(ckpts):
    from modo_sim.bench.world_model_api import POSE_IDX, StateContext

    wm = sd.SimpleDynamicsStateWM(ckpts["ridge"])
    rng = np.random.default_rng(4)
    states = _states(2, rng)
    frames = np.zeros((2, 128, 128, 3), np.uint8)
    poses = StateContext(wm).reset(frames, np.zeros((1, 2)), states)
    np.testing.assert_allclose(poses, states[:, POSE_IDX], rtol=1e-6)
    np.testing.assert_allclose(wm.S[0], states[-1])
    assert wm.step(np.array([0.3, -0.2])).shape == (6,)
    with pytest.raises(ValueError, match="state track"):
        wm.reset(frames, np.zeros((1, 2)))
