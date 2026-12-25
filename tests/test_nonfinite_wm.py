# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A world model that returns non-finite poses fails those episodes and is counted (issue #138)."""

import numpy as np
import pytest

from modo_sim.bench import fidelity as fb
from modo_sim.bench.world_model_api import WorldModelAPI


class Diverging(WorldModelAPI):
    """Holds the context pose; from step 10 on, start states with an even seed get NaN poses."""

    name = "diverging"
    context = 1
    privileged = True
    batched = True
    nan_from = 10

    @staticmethod
    def _pose(s):
        return np.concatenate([s[..., 0:2], s[..., 4:6], s[..., 6:8]], -1).astype(np.float32)

    def reset(self, frames, actions, states=None):
        self.p, self.t = self._pose(states[-1]), 0
        self.bad = bool(int(round(float(states[-1][0]) * 1e6)) % 2 == 0)  # a fixed, start-state-dependent split
        return self._pose(states)

    def step(self, action):
        self.t += 1
        return np.full(6, np.nan, np.float32) if self.bad and self.t >= self.nan_from else self.p.copy()

    def reset_batch(self, frames, actions, states=None):
        self.ep = [Diverging() for _ in range(len(states))]
        return np.stack([m.reset(None, None, s) for m, s in zip(self.ep, states)])

    def step_batch(self, actions):
        return np.stack([m.step(a) for m, a in zip(self.ep, actions)])


class AlwaysNaN(Diverging):
    name = "always-nan"
    batched = False

    def reset(self, frames, actions, states=None):
        return np.full((len(states), 6), np.nan, np.float32)


@pytest.fixture(autouse=True)
def _allow(monkeypatch):
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")


def _expected_bad(seeds):
    import gymnasium as gym

    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    out = []
    for sd in seeds:
        obs, _ = env.reset(seed=sd)
        out.append(int(round(float(obs["state"][0]) * 1e6)) % 2 == 0)
    env.close()
    return out


@pytest.mark.parametrize("batch", [False, True])
def test_nan_episodes_fail_and_are_counted(batch):
    r = fb.run_benchmark(f"{__name__}:Diverging", seeds=4, horizon=20, bootstrap=0, batch=batch)
    bad = _expected_bad(range(200000, 200004))
    assert any(bad) and not all(bad)
    for p in r["policies"]:
        wm = p["wm_final_coverage_per_seed"]
        assert all(np.isfinite(wm)) and p["nonfinite_episodes"] == sum(bad)
        assert [w for w, b in zip(wm, bad) if b] == [0.0] * sum(bad)
    assert r["summary"]["n_nonfinite_episodes"] == 2 * sum(bad)
    assert np.isfinite(r["summary"]["mean_abs_gap"])


def test_batch_and_single_agree_with_nan_episodes():
    a = fb.run_benchmark(f"{__name__}:Diverging", seeds=4, horizon=20, bootstrap=0, batch=False)
    b = fb.run_benchmark(f"{__name__}:Diverging", seeds=4, horizon=20, bootstrap=0, batch=True)
    for pa, pb in zip(a["policies"], b["policies"]):
        assert pa["wm_final_coverage_per_seed"] == pb["wm_final_coverage_per_seed"]
        assert pa["nonfinite_episodes"] == pb["nonfinite_episodes"]


def test_non_finite_context_read_fails_every_episode():
    r = fb.run_benchmark(f"{__name__}:AlwaysNaN", seeds=2, horizon=8, bootstrap=0)
    for p in r["policies"]:
        assert p["wm_final_coverage_per_seed"] == [0.0, 0.0] and p["nonfinite_episodes"] == 2


def test_finite_runs_have_no_new_fields():
    r = fb.run_benchmark("oracle", seeds=1, horizon=8, bootstrap=0)
    assert "n_nonfinite_episodes" not in r["summary"]
    assert all("nonfinite_episodes" not in p for p in r["policies"])
