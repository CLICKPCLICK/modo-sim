# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Time-step convergence check (issue #144)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import timestep_convergence as tc  # noqa: E402


def test_nominal_setting_reproduces_the_environment_exactly():
    actions, states = tc.record(("random",), 200000, 25)
    final, cov = tc.replay(actions, 200000, 1)
    np.testing.assert_array_equal(final, states[-1].astype(np.float64))
    env = tc.make_env(factor=1)
    assert env.n_substeps == 10 and abs(env.backend.model.opt.timestep - 0.002) < 1e-12
    env.close()


def test_finer_steps_keep_the_control_period():
    env = tc.make_env(factor=4)
    assert env.n_substeps == 40
    assert abs(env.backend.model.opt.timestep * env.n_substeps - 0.02) < 1e-12
    env.close()
    fresh = tc.make_env(factor=1)                       # the scene file itself is untouched
    assert abs(fresh.backend.model.opt.timestep - 0.002) < 1e-12
    fresh.close()


def test_report_on_one_start_state(tmp_path):
    out = tmp_path / "t.json"
    assert tc.main(["--seeds", "1", "--horizon", "15", "--factors", "1", "2", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert [f["factor"] for f in r["factors"]] == [1, 2]
    one = r["factors"][0]
    assert one["block_pos_err_cm"]["max"] == 0.0 and one["success_agreement"] == 1.0 and one["n_episodes"] == 2
    assert r["factors"][1]["substeps"] == 20
