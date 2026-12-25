# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Outside world models on the pick-and-place benchmark: interface, oracle, loading."""

import sys
import types

import numpy as np
import pytest

from modo_sim.bench import pick_place_fidelity as ppf
from modo_sim.bench.pick_place_api import PickPlaceOracle, PickPlaceWorldModelAPI, load_pick_place_model
from modo_sim.env.pick_place import ModoPickPlaceEnv


@pytest.mark.parametrize("name", ["expert_eps0", "expert_eps0.5"])
def test_oracle_reproduces_physics(name: str) -> None:
    env = ModoPickPlaceEnv(obs_mode="rgb_state")
    make = ppf.benchmark_policies()[name]
    oracle = PickPlaceOracle()
    for seed in (100_000, 100_001):
        gt = ppf.ground_truth(make, seed, 120, oracle.context, env)
        im = ppf.success_in_context(gt, oracle.context) or ppf.imagined_api(make, seed, gt, oracle, 120)
        assert im["success"] == gt["success"] and im["first_success"] == gt["first_success"]
        np.testing.assert_allclose(im["final_state"][:11], gt["final_state"][:11], atol=1e-5)
        assert abs(im["progress"] - gt["progress"]) < 1e-5
    env.close()


class _Still(PickPlaceWorldModelAPI):
    """A world model in which nothing moves (an outside class for the test)."""

    name, context = "still", 3

    def reset(self, frames, actions, target, states=None, sim_state=None):
        self.s = np.zeros(13, np.float32)
        self.s[2], self.s[3], self.s[6], self.s[7] = 0.1, 0.04, 0.02, 1.0
        self.s[11:13] = target
        return np.repeat(self.s[None], len(frames), 0)

    def step(self, action):
        return self.s.copy()


def test_an_outside_class_is_scored_with_one_call(monkeypatch) -> None:
    mod = types.ModuleType("outside_pp_model")
    mod.Still = _Still
    monkeypatch.setitem(sys.modules, "outside_pp_model", mod)
    names = list(ppf.benchmark_policies())[:3]
    res = ppf.run("outside_pp_model:Still", seeds=2, horizon=30, policies=names, log=lambda *_: None)
    assert res["summary"]["context"] == 3 and len(res["policies"]) == 3
    assert all(r["wm_success"] == 0.0 for r in res["policies"])   # nothing moves, nothing succeeds


def test_privileged_outside_models_are_refused(monkeypatch) -> None:
    class Peek(_Still):
        privileged = True

    mod = types.ModuleType("outside_pp_peek")
    mod.Peek = Peek
    monkeypatch.setitem(sys.modules, "outside_pp_peek", mod)
    monkeypatch.delenv("MODO_ALLOW_PRIVILEGED", raising=False)
    with pytest.raises(PermissionError):
        load_pick_place_model("outside_pp_peek:Peek")
    assert isinstance(load_pick_place_model("oracle"), PickPlaceOracle)
