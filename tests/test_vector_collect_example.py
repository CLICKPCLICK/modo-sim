# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""examples/vector_collect.py: shapes, dropped autoreset steps and seeded reproducibility (issue #182)."""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("vector_collect", Path(__file__).parents[1] / "examples/vector_collect.py")
vc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vc)


def test_collect_shapes_and_reproducible():
    a = vc.collect(num_envs=2, steps=5, seed=3, vectorization_mode="sync")
    b = vc.collect(num_envs=2, steps=5, seed=3, vectorization_mode="sync")
    n = len(a["action"])
    assert n == 10                                     # no episode ends in 5 steps
    assert a["obs"].shape == a["next_obs"].shape == (n, a["obs"].shape[1])
    assert a["action"].shape == (n, 2)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c = vc.collect(num_envs=2, steps=5, seed=4, vectorization_mode="sync")
    assert not np.array_equal(a["action"], c["action"])


def test_steps_after_an_episode_end_are_dropped():
    a = vc.collect(num_envs=2, steps=6, seed=0, vectorization_mode="sync", env_id="ModoPushT-v0")
    # chained transitions of one copy: next_obs of step t is obs of step t+1 while the episode runs
    e0 = a["env"] == 0
    np.testing.assert_allclose(a["next_obs"][e0][:-1], a["obs"][e0][1:])


def test_main_writes_npz(tmp_path, monkeypatch):
    out = tmp_path / "v.npz"
    monkeypatch.setattr("sys.argv", ["x", "--num-envs", "2", "--steps", "3", "--sync", "--out", str(out)])
    vc.main()
    assert len(np.load(out)["action"]) == 6


def test_autoreset_step_dropped_at_episode_end():
    a = vc.collect(num_envs=2, steps=302, seed=1, vectorization_mode="sync")
    assert int(a["truncated"].sum()) == 2              # 300-step episodes end once per copy
    assert len(a["action"]) == 2 * 302 - 2             # the reset step after each end is not a transition
