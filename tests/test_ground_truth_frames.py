# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rendering only the frames a world model sees leaves the physics rollout unchanged."""

import numpy as np
import pytest

from modo_sim.bench.policies import make_policy
from modo_sim.bench.protocol import cached_ground_truth, run_ground_truth
from modo_sim.physics.mujoco_backend import MujocoBackend


@pytest.mark.parametrize("env_id", ["ModoPushT-v0", "ModoPushTGoal-v0"])
def test_n_frames_gives_the_same_rollout(env_id):
    full = run_ground_truth(make_policy(("random",)), 3, 30, 4, backend=MujocoBackend(), env_id=env_id)
    short = run_ground_truth(make_policy(("random",)), 3, 30, 4, backend=MujocoBackend(), env_id=env_id, n_frames=8)
    for i, (a, b) in enumerate(zip(full, short)):
        if i == 1:
            assert b.shape[0] == 8 and np.array_equal(a[:8], b)
        else:
            assert np.array_equal(a, b)


def test_cache_is_written_whole_and_read_back(tmp_path):
    pol = make_policy(("random",))
    first = cached_ground_truth(tmp_path, pol, 5, 20, 4, True, MujocoBackend())
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].suffix == ".npz"  # no temporary file left behind
    again = cached_ground_truth(tmp_path, make_policy(("random",)), 5, 20, 4, True, MujocoBackend())
    for a, b in zip(first, again):
        assert np.array_equal(a, b)
