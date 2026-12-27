# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Optional model-reported velocities in the world-model API (issue #239)."""
import sys
import textwrap

import pytest

from modo_sim.bench import fidelity as fb
from modo_sim.bench.check import check

MODULE = textwrap.dedent('''
    import numpy as np
    from modo_sim.bench.world_model_api import PhysicsOracle


    class VelocityOracle(PhysicsOracle):
        """The physics oracle reporting the simulator's own velocities through the optional API."""

        name = "velocity_oracle"
        predicts_velocity = True

        def velocity(self):
            s = self.full_state()
            return s[[2, 3, 8, 9, 10]].astype(np.float32)


    class BadVelocity(VelocityOracle):
        name = "bad_velocity"

        def velocity(self):
            return np.zeros(3, np.float32)
''')


@pytest.fixture()
def models(tmp_path, monkeypatch):
    (tmp_path / "velmodels.py").write_text(MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")   # the stand-in reads true states, as the oracle does
    yield "velmodels:VelocityOracle", "velmodels:BadVelocity"
    sys.modules.pop("velmodels", None)


def test_summary_records_the_model_velocity_and_batch_matches_single(models):
    good, _ = models
    kw = dict(expert_eps=(0.0, 0.5), references=False, seeds=2, horizon=30, bootstrap=0)
    single = fb.run_benchmark(good, batch=False, **kw)
    batched = fb.run_benchmark(good, batch=True, **kw)
    assert single["summary"]["velocity_source"] == "model" == batched["summary"]["velocity_source"]
    for a, b in zip(single["policies"], batched["policies"]):
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
        assert a["wm_final_coverage_per_seed"] == pytest.approx(b["wm_final_coverage_per_seed"], abs=1e-9)
    # the policies really read the model's velocities: with the simulator's own they match the true-velocity oracle
    ref = fb.run_benchmark("oracle-true-velocity", batch=False, **kw)
    for a, r in zip(single["policies"], ref["policies"]):
        assert a["wm_final_coverage_per_seed"] == pytest.approx(r["wm_final_coverage_per_seed"], abs=1e-6)


def test_models_without_the_method_get_no_field():
    res = fb.run_benchmark("oracle", expert_eps=(0.0,), references=False, seeds=1, horizon=10, bootstrap=0)
    assert "velocity_source" not in res["summary"]
    assert "velocity_source" not in fb.run_benchmark("oracle-true-velocity", expert_eps=(0.0,), references=False,
                                                     seeds=1, horizon=10, bootstrap=0)["summary"]
    rep = check("oracle", episodes=2, steps=5)
    assert "velocity_source" not in rep and "model_velocity" not in rep["checks"]


def test_checker_validates_the_velocity(models):
    good, bad = models
    rep = check(good, episodes=2, steps=5)
    assert rep["ok"] and rep["velocity_source"] == "model" and rep["checks"]["model_velocity"]["ok"]
    rep = check(bad, episodes=2, steps=5)
    assert not rep["ok"] and any("shape (3,)" in e for e in rep["errors"])


def test_velocity_order_is_documented():
    from modo_sim.bench.world_model_api import WorldModelAPI

    assert WorldModelAPI.predicts_velocity is False
    assert "yaw rate" in WorldModelAPI.velocity.__doc__
