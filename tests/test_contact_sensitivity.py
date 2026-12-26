# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Contact parameter sensitivity (issue #143)."""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import contact_sensitivity as cs  # noqa: E402


def test_perturbations_change_the_model_only():
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    m = env.backend.model
    f0 = m.geom_friction[:, 0].copy()
    dict(cs.GRID["friction"])["x0.5"](m)
    np.testing.assert_allclose(m.geom_friction[:, 0], 0.5 * f0)
    dict(cs.GRID["iterations"])["10"](m)
    assert m.opt.iterations == 10
    env.close()
    fresh = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    np.testing.assert_allclose(fresh.backend.model.geom_friction[:, 0], f0)   # scene file untouched
    assert fresh.backend.model.opt.iterations == 100
    fresh.close()


def test_one_start_state_two_perturbations(tmp_path):
    params = {"friction": [cs.GRID["friction"][0]], "noop": [("same", lambda m: None)]}
    r = cs.sensitivity([200000], horizon=15, params=params)
    rows = {(x["param"], x["policy"]): x for x in r["perturbations"]}
    assert len(r["perturbations"]) == 4
    for pol in ("expert_eps0", "random"):
        same = rows[("noop", pol)]
        assert same["block_pos_change_cm"]["max"] == 0.0 and same["success_rate_change"] == 0.0
    assert set(r["nominal"]) == {"expert_eps0", "random"}
    out = tmp_path / "c.json"
    assert cs.main(["--seeds", "1", "--horizon", "5", "--params", "iterations", "--out", str(out)]) == 0
    assert {x["value"] for x in json.loads(out.read_text())["perturbations"]} == {"10", "50"}
