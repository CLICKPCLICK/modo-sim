# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Actuator model (issue #464): fit recovers a known lag, rate conversion, env option, script."""
import json
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.real.actuator import Actuator, ActuatorModel, fit, simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import actuator_model as am  # noqa: E402

TRUE = ActuatorModel(gain=0.8, delay=2, lag=0.5, noise=0.0005, rate_hz=10.0)


def _commands(n_eps=20, steps=80, seed=0):
    """Smooth random commands, as a policy's would be."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_eps):
        u = np.cumsum(rng.normal(0, 0.004, (steps, 2)), axis=0)
        out.append(np.clip(u, -0.02, 0.02))
    return out


def test_fit_recovers_a_known_lag():
    rng = np.random.default_rng(1)
    pairs = [(u, simulate(TRUE, u, rng)) for u in _commands()]
    r = fit(pairs, rate_hz=10.0, max_delay=4)
    m = r["model"]
    assert m.delay == 2
    assert m.lag == pytest.approx(0.5, abs=0.05) and m.gain == pytest.approx(0.8, abs=0.05)
    assert m.noise == pytest.approx(0.0005, rel=0.15) and r["r2"] > 0.9
    assert r["per_delay"][2]["sensible"] and r["per_delay"][2]["rms"] == min(v["rms"] for v in r["per_delay"].values())


def test_fit_without_lag_and_falls_back_to_a_pure_gain():
    rng = np.random.default_rng(2)
    plain = ActuatorModel(gain=0.6, delay=0, lag=0.0, noise=0.0002, rate_hz=10.0)
    m = fit([(u, simulate(plain, u, rng)) for u in _commands(seed=3)], 10.0)["model"]
    assert m.delay == 0 and m.lag == pytest.approx(0.0, abs=0.05) and m.gain == pytest.approx(0.6, abs=0.03)
    # achieved motion opposite to the command: no sensible lagged fit, a pure (negative) gain remains
    u = _commands(n_eps=5, seed=4)
    r = fit([(x, -x) for x in u], 10.0, max_delay=2)
    assert r["model"].lag == 0.0 and r["model"].gain == pytest.approx(-1.0) and not any(
        v["sensible"] for v in r["per_delay"].values())
    with pytest.raises(ValueError):
        fit([], 10.0)


def test_rate_conversion_keeps_seconds():
    m50 = TRUE.at_rate(50.0)
    assert m50.delay == 10 and m50.rate_hz == 50.0 and m50.gain == TRUE.gain
    assert m50.time_constant_s == pytest.approx(TRUE.time_constant_s)
    assert m50.noise == pytest.approx(TRUE.noise / math.sqrt(5))
    assert m50.at_rate(10.0).lag == pytest.approx(TRUE.lag) and m50.at_rate(10.0).delay == 2
    assert ActuatorModel.from_dict(m50.to_dict()) == m50
    with pytest.raises(ValueError):
        ActuatorModel(lag=1.0)


def test_actuator_steps():
    a = Actuator(ActuatorModel(gain=1.0, delay=1, lag=0.0, noise=0.0), np.random.default_rng(0))
    out = [a.step(np.array([1.0, 2.0])) for _ in range(3)]
    assert np.allclose(out[0], 0) and np.allclose(out[1], [1, 2]) and np.allclose(out[2], [1, 2])


def _roll(mode, acts, **kw):
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode=mode, **kw).unwrapped
    env.reset(seed=200002)
    out = [env.step(a)[0]["state"].copy() for a in acts]
    env.close()
    return np.array(out)


ACTS = np.random.default_rng(5).uniform(-1, 1, (25, 2)).astype(np.float32)


@pytest.mark.parametrize("mode", ["position", "delta"])
def test_env_default_and_identity_actuator_are_unchanged(mode):
    base = _roll(mode, ACTS)
    np.testing.assert_array_equal(base, _roll(mode, ACTS, actuator=None))
    ident = ActuatorModel(gain=1.0, delay=0, lag=0.0, noise=0.0).to_dict()
    np.testing.assert_allclose(_roll(mode, ACTS, actuator=ident), base, atol=1e-5)


def test_env_actuator_slows_and_delays_the_pusher():
    slow = ActuatorModel(gain=1.0, delay=3, lag=0.8, noise=0.0).to_dict()
    hold = np.tile(np.array([[0.8, 0.8]], np.float32), (40, 1))
    ideal, lagged = _roll("position", hold), _roll("position", hold, actuator=slow)
    d_ideal = np.hypot(*(ideal[:, :2] - [0.252, 0.252]).T)
    d_lag = np.hypot(*(lagged[:, :2] - [0.252, 0.252]).T)
    assert np.all(d_lag[:10] >= d_ideal[:10] - 1e-6) and d_lag[5] > d_ideal[5] + 0.01
    noisy = ActuatorModel(gain=1.0, noise=0.002).to_dict()
    a, b = _roll("position", hold, actuator=noisy), _roll("position", hold, actuator=noisy)
    np.testing.assert_array_equal(a, b)                         # seeded by the env's reset


def _lerobot(root, n_eps=6, steps=40):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 10, "features": {}}))
    rng = np.random.default_rng(6)
    for e, u in enumerate(_commands(n_eps, steps, seed=7)):
        y = simulate(TRUE, u, rng)
        pos = np.r_[[[0.5, 0.0]], 0.5 + np.cumsum(y, axis=0)][:steps]
        pd.DataFrame({"observation.state": [np.r_[p, np.zeros(6)].astype(np.float32) for p in pos],
                      "action": [np.r_[c, np.zeros(5)].astype(np.float32) for c in u],
                      "episode_index": np.full(steps, e), "frame_index": np.arange(steps),
                      "timestamp": np.arange(steps) / 10}).to_parquet(root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
    return root


def test_script_fit_and_rank_with_resume(tmp_path):
    ds = _lerobot(tmp_path / "ds")
    model = tmp_path / "act.json"
    assert am.main(["fit", "--dataset", str(ds), "--out", str(model)]) == 0
    d = json.loads(model.read_text())
    assert d["fitted"]["delay"] == 2 and d["control"]["rate_hz"] == 50.0 and d["episodes"] == 6
    out = tmp_path / "run"
    args = ["rank", "--model", str(model), "--expert-eps", "0", "--seeds", "2", "--horizon", "8", "--out-dir", str(out)]
    assert am.main(args) == 0
    res = json.loads((out / "actuator_model.json").read_text())
    assert set(res["mean_final_coverage"]) == {"ideal", "fitted"} and res["actuator"]["rate_hz"] == 50.0
    lines = (out / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 2 * 3 * 2
    assert am.main(args) == 0 and (out / "episodes.jsonl").read_text().splitlines() == lines
