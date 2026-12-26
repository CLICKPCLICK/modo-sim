# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoInsert-v0 [EXPERIMENTAL]: planar peg insertion (issue #154)."""
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.env import scene_path
from modo_sim.env.insert import SLOT_ENTRANCE_Y, InsertExpert
from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH


@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
def test_check_env_passes(obs_mode):
    env = gym.make("ModoInsert-v0", obs_mode=obs_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_registered_with_its_scene_and_seeded_resets():
    assert scene_path("ModoInsert-v0") == str(INSERT_SCENE_PATH)
    env = gym.make("ModoInsert-v0", obs_mode="state")
    for seed in range(200000, 200020):
        a, info = env.reset(seed=seed)
        b, _ = env.reset(seed=seed)
        s = a["state"]
        assert s.shape == (11,) and np.array_equal(s, b["state"])
        assert abs(s[4]) <= 0.05 and 0.08 <= s[5] <= 0.15 and abs(np.arctan2(s[7], s[6])) <= 0.3
        assert info["insertion_depth"] == 0.0 and not info["is_success"]
    env.close()


def test_insertion_depth_and_success_from_the_pose():
    env = gym.make("ModoInsert-v0", obs_mode="state").unwrapped
    env.reset(seed=0)
    b, d, q = env.backend, env.backend.data, env.backend._qpos_idx

    def place(x, y, yaw):
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = x, y, yaw
        mujoco.mj_forward(b.model, d)
        _, done, info = env._compute_metrics_and_reward()
        return done, info

    done, info = place(0.0, SLOT_ENTRANCE_Y + 0.11 - 0.06, 0.0)       # stem tip 6 cm past the entrance
    assert info["insertion_depth"] == pytest.approx(0.06, abs=1e-6) and done
    done, info = place(0.0, SLOT_ENTRANCE_Y + 0.11 - 0.03, 0.0)       # only 3 cm in
    assert info["insertion_depth"] == pytest.approx(0.03, abs=1e-6) and not done
    done, info = place(0.08, SLOT_ENTRANCE_Y + 0.11 - 0.06, 0.0)      # beside the slot: not inserted
    assert info["insertion_depth"] == 0.0 and not done
    env.close()


@pytest.mark.parametrize("seed", [200004, 200005, 200012])
def test_expert_inserts_with_a_short_budget(seed):
    env = gym.make("ModoInsert-v0", obs_mode="state")
    obs, _ = env.reset(seed=seed)
    ex = InsertExpert(env)
    ex.reset()
    for _ in range(150):
        obs, _, term, _, info = env.step(ex(obs))
        if term:
            break
    assert info["is_success"] and info["insertion_depth"] >= 0.05
    env.close()


def test_push_t_is_unchanged():
    env = gym.make("ModoPushT-v0", obs_mode="state")
    assert scene_path("ModoPushT-v0") is None
    s, _ = env.reset(seed=0)
    assert s["state"].shape == (11,)
    env.close()
