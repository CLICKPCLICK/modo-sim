# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench.ensemble import EnsembleWorldModel, combine_results
from modo_sim.bench.world_model_api import WorldModelAPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


class Const(WorldModelAPI):
    def __init__(self, pose, context=2):
        self.pose = np.asarray(pose, float)
        self.context = context
        self.name = "const"

    def reset(self, frames, actions, states=None):
        return np.tile(self.pose, (self.context, 1))

    def step(self, action):
        return self.pose.copy()


def test_mean_pose_and_yaw_normalised():
    a = Const([0, 0, 0, 0, 1, 0])
    b = Const([2, 2, 2, 2, 0, 1])
    ens = EnsembleWorldModel([a, b])
    p = ens.step(np.zeros(2))
    assert np.allclose(p[:4], 1.0)
    assert np.isclose(np.hypot(p[4], p[5]), 1.0)
    assert ens.reset(None, None).shape == (2, 6)


def test_rejects_bad_members():
    with pytest.raises(ValueError):
        EnsembleWorldModel([Const([0] * 6)])
    with pytest.raises(ValueError):
        EnsembleWorldModel([Const([0] * 6), Const([0] * 6, context=3)])


def _result(wm):
    return {"summary": {"env_id": "e", "protocol": "1.0", "horizon": 10, "first_seed": 0, "seeds": 2},
            "policies": [{"policy": "p", "gt_final_coverage_per_seed": [0.96, 0.5],
                          "wm_final_coverage_per_seed": wm}]}


def test_combine_mean_and_vote():
    rs = [_result([0.96, 0.2]), _result([0.97, 0.4]), _result([0.5, 0.96])]
    mean = combine_results(rs, "mean")["policies"][0]
    assert np.allclose(mean["wm_final_coverage_per_seed"], [(0.96 + 0.97 + 0.5) / 3, (0.2 + 0.4 + 0.96) / 3])
    vote = combine_results(rs, "vote")["policies"][0]["wm_final_coverage_per_seed"]
    assert vote[0] >= 0.95 and vote[1] < 0.95


def test_combine_refuses_other_episodes():
    a, b = _result([0.9, 0.9]), _result([0.9, 0.9])
    b2 = copy.deepcopy(b)
    b2["policies"][0]["gt_final_coverage_per_seed"] = [0.1, 0.1]
    with pytest.raises(ValueError):
        combine_results([a, b2])
    b3 = copy.deepcopy(b)
    b3["summary"]["horizon"] = 20
    with pytest.raises(ValueError):
        combine_results([a, b3])


def test_committed_report_up_to_date():
    import cross_family_ensemble as m
    assert m.main(["--check"]) == 0
    res = json.loads((ROOT / "research/results/analysis/cross_family_ensemble.json").read_text())
    assert set(res["ensembles"]) == set(m.ENSEMBLES)
