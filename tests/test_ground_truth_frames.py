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


def test_cache_renders_missing_frames_for_a_longer_context(tmp_path):
    """A cache made for a short context is reused for a longer one: the missing frames are rendered (#304)."""
    b = MujocoBackend()
    short = cached_ground_truth(tmp_path, make_policy(("expert", 0.25)), 7, 20, 1, True, b, keep_frames=1)
    assert short[1].shape[0] == 1
    longer = cached_ground_truth(tmp_path, make_policy(("expert", 0.25)), 7, 20, 4, True, b, keep_frames=12)
    fresh = run_ground_truth(make_policy(("expert", 0.25)), 7, 20, 4, backend=b, n_frames=12)
    assert longer[1].shape[0] == 12 and np.array_equal(longer[1], fresh[1][:12])
    for i in (0, 2, 3, 4):
        assert np.array_equal(longer[i], short[i])
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and np.load(files[0])["frames"].shape[0] == 12   # the entry was updated


def test_cache_refuses_a_stale_entry(tmp_path):
    b = MujocoBackend()
    cached_ground_truth(tmp_path, make_policy(("random",)), 5, 10, 1, True, b, keep_frames=1)
    path = next(tmp_path.iterdir())
    z = dict(np.load(path))
    z["states"] = z["states"] + 1.0                       # pretend the stored physics differs
    np.savez_compressed(path, **z)
    with pytest.raises(ValueError, match="differs from a fresh one"):
        cached_ground_truth(tmp_path, make_policy(("random",)), 5, 10, 4, True, b, keep_frames=8)
