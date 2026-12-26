# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTwo-v0 [EXPERIMENTAL]: two T blocks and two targets (issue #133)."""
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.env.push_two import MIN_BLOCK_GAP, STATE_DIM, PushTwoExpert


@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
def test_check_env_passes(obs_mode):
    env = gym.make("ModoPushTwo-v0", obs_mode=obs_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_reset_is_seeded_and_keeps_the_blocks_apart():
    env = gym.make("ModoPushTwo-v0", obs_mode="state")
    for seed in range(200000, 200020):
        a, info = env.reset(seed=seed)
        b, _ = env.reset(seed=seed)
        s = a["state"]
        assert s.shape == (STATE_DIM,) and np.array_equal(s, b["state"])
        assert np.linalg.norm(s[4:6] - s[11:13]) >= MIN_BLOCK_GAP - 1e-6
        assert {"coverage1", "coverage2", "coverage", "is_success"} <= set(info)
        assert info["coverage"] == pytest.approx(0.5 * (info["coverage1"] + info["coverage2"]))
    env.close()


def test_success_needs_both_blocks_on_their_targets():
    env = gym.make("ModoPushTwo-v0", obs_mode="state").unwrapped
    env.reset(seed=0)
    b, d = env.backend, env.backend.data
    (g1, y1), (g2, y2) = b.get_target_pose(), env.target2_pose()
    d.qpos[b._qpos_idx["t_x"]], d.qpos[b._qpos_idx["t_y"]], d.qpos[b._qpos_idx["t_yaw"]] = g1[0], g1[1], y1
    d.qpos[env._q2["t2_x"]], d.qpos[env._q2["t2_y"]], d.qpos[env._q2["t2_yaw"]] = 0.0, -0.25, 0.0
    mujoco.mj_forward(b.model, d)
    _, done, info = env._compute_metrics_and_reward()
    assert info["coverage1"] == pytest.approx(1.0) and info["coverage2"] < 0.5 and not done
    d.qpos[env._q2["t2_x"]], d.qpos[env._q2["t2_y"]], d.qpos[env._q2["t2_yaw"]] = g2[0], g2[1], y2
    mujoco.mj_forward(b.model, d)
    _, done, info = env._compute_metrics_and_reward()
    assert done and info["is_success"] and info["coverage"] == pytest.approx(1.0)
    env.close()


def test_expert_solves_a_seed_with_a_short_budget():
    env = gym.make("ModoPushTwo-v0", obs_mode="state")
    obs, _ = env.reset(seed=200006)
    ex = PushTwoExpert(env)
    ex.reset()
    for _ in range(300):
        obs, _, term, _, info = env.step(ex(obs))
        if term:
            break
    assert info["is_success"]
    env.close()


def test_push_t_is_unchanged_by_the_new_task():
    a = gym.make("ModoPushT-v0", obs_mode="state")
    s, _ = a.reset(seed=0)
    assert s["state"].shape == (11,)
    two = gym.make("ModoPushTwo-v0", obs_mode="state")
    t, _ = two.reset(seed=0)
    # the first block and the pusher are drawn exactly as in Push-T
    np.testing.assert_array_equal(t["state"][:11], s["state"])
    a.close()
    two.close()
