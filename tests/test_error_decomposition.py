# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Error decomposition: perception, one-step, open loop, closed loop (benchmarks/error_decomposition.py, issue #244)."""
from pathlib import Path
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import error_decomposition as ed  # noqa: E402

STAND_IN = textwrap.dedent('''
    import numpy as np
    from modo_sim.bench.world_model_api import PhysicsOracle


    class Drifter(PhysicsOracle):
        """Exact physics, but every predicted pose has the block pushed further in x (1 mm per step since reset)."""

        name = "drifter"

        def __init__(self):
            super().__init__(true_velocity=True)

        def reset(self, frames, actions, states=None):
            self.n = 0
            return super().reset(frames, actions, states)

        def step(self, action):
            self.n += 1
            p = super().step(action).copy()
            p[2] += 0.001 * self.n
            return p
''')


def test_attribution_splits_the_closed_loop_error():
    a = ed.attribute(0.01, 0.03, 0.08, 0.10)
    assert a["parts"] == pytest.approx({"perception": 0.01, "one_step": 0.02, "compounding": 0.05,
                                        "closed_loop_feedback": 0.02})
    assert sum(a["shares"].values()) == pytest.approx(1.0)
    neg = ed.attribute(0.0, 0.01, 0.10, 0.05)            # the policy's feedback corrected part of the drift
    assert neg["parts"]["closed_loop_feedback"] == pytest.approx(-0.05)
    assert all(v is None for v in ed.attribute(0, 0, 0, 0)["shares"].values())


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows the oracle replay is not bit-exact with physics once rendering runs (an error of 0.016 seen on the Mesa CI runner), as golden physics differs off Linux")
def test_oracle_gives_zero_error_at_every_stage():
    res = ed.run("oracle-true-velocity", [("expert", 0.0), ("expert", 0.5)], seeds=2, horizon=40, every=4,
                 log=lambda m: None)
    for stage in ed.STAGES:
        assert res["all"][stage]["block_cm"] < 1e-3 and res["all"][stage]["coverage_error"] < 1e-3, stage
    assert res["seeds"] == 2 and res["horizon"] == 40 and res["one_step_every"] == 4


def test_a_drifting_model_shows_one_step_and_compounding_error(tmp_path, monkeypatch):
    (tmp_path / "drift_model.py").write_text(STAND_IN)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    res = ed.run("drift_model:Drifter", [("hold",)], seeds=1, horizon=30, every=3, log=lambda m: None)
    s = res["all"]
    assert s["perception"]["block_cm"] < 1e-3                       # it reads the true context
    assert s["one_step"]["block_cm"] == pytest.approx(0.1, abs=1e-3)  # 1 mm after one step
    assert s["open_loop"]["block_cm"] == pytest.approx(2.9, abs=0.01)  # 29 steps after the hand-over
    assert s["closed_loop"]["block_cm"] == pytest.approx(2.9, abs=0.05)
    sys.modules.pop("drift_model", None)
