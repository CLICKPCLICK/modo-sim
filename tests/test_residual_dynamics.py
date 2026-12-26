# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Hybrid world model: mis-set MuJoCo plus a learned residual (issue #150), on a tiny local fixture."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural import residual_dynamics as rd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    d = tmp_path_factory.mktemp("res")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "expert",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "40", "--workers", "1",
                        "--out", str(d / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    res = rd.train(d / "data", d / "res.pt", steps=600, log=lambda *a: None)
    return d, res


def test_mis_set_simulator_round_trips_its_state():
    sim = rd.MisSetSim(0.5)
    s = np.array([0.05, -0.02, 0.1, 0.0, 0.1, 0.05, np.cos(0.3), np.sin(0.3), 0.0, 0.01, 0.2], np.float32)
    sim.set_state(s)
    np.testing.assert_allclose(sim.state(), s, atol=1e-6)
    nominal = rd.MisSetSim(1.0)
    assert sim.b.model.dof_frictionloss.sum() < nominal.b.model.dof_frictionloss.sum()


def test_residual_reduces_the_one_step_error(fixture):
    _, res = fixture
    assert res["val_mae_hybrid"] < 0.7 * res["val_mae_sim"]
    assert np.mean(res["losses"][-50:]) < np.mean(res["losses"][:50])


def test_adapter_passes_the_world_model_check(fixture, monkeypatch):
    from modo_sim.bench.check import check

    d, _ = fixture
    monkeypatch.setenv("MODO_RESIDUAL_CKPT", str(d / "res.pt"))
    rep = check("modo_sim.neural.residual_dynamics:HybridResidualWM", episodes=2, steps=8)
    assert rep["ok"], rep
    assert rep["checks"]["batch_parity"]["ok"] in (True, None)
    assert rep["checks"]["determinism"]["ok"] and rep["checks"]["action_response"]["ok"]
    assert not rd.HybridResidualWM(d / "res.pt").privileged


def test_without_residual_is_the_plain_mis_set_simulator(fixture):
    d, _ = fixture
    plain = rd.HybridResidualWM(d / "res.pt", use_residual=False)
    assert plain.name == "misset_sim"
    with pytest.raises(RuntimeError, match="MODO_RESIDUAL_CKPT"):
        import os
        os.environ.pop("MODO_RESIDUAL_CKPT", None)
        rd.HybridResidualWM()
