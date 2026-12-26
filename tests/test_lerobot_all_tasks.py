# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot integration for every registered Modo task (issue #131); local envs only."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from modo_sim.integrations.lerobot import TASK_SPECS, make_env, sim_settings
from modo_sim.integrations.lerobot.env import task_names
from modo_sim.integrations.lerobot.envhub import env as envhub

TASKS = sorted(TASK_SPECS)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("obs_type", ["pixels_agent_pos", "environment_state_agent_pos"])
def test_every_task_builds_and_steps_with_the_documented_keys(task, obs_type):
    env = make_env(task, obs_type=obs_type)
    names = task_names(task)
    obs, info = env.reset(seed=200000)
    assert set(obs) == ({"pixels", "agent_pos"} if obs_type.startswith("pixels") else {"environment_state", "agent_pos"})
    assert obs["agent_pos"].shape == (len(names["state"]),)
    if "environment_state" in obs:
        assert obs["environment_state"].shape == (len(names["env_state"]),)
    if "pixels" in obs:
        assert obs["pixels"].shape == (128, 128, 3) and obs["pixels"].dtype == np.uint8
    assert env.action_space.shape == (len(names["action"][env.action_mode]),)
    obs, reward, term, trunc, info = env.step(env.action_space.sample() * 0)
    assert isinstance(info["is_success"], bool) and "metrics" in info
    assert env.observation_space.contains(obs)
    feats = sim_settings(task, obs_type=obs_type)["features"]
    assert feats["action"] == env.action_space.shape
    assert env.task == task and env.task_description == TASK_SPECS[task]["description"]
    env.close()


def test_goal_task_puts_the_target_in_environment_state():
    env = make_env("ModoPushTGoal-v0", obs_type="environment_state_agent_pos")
    obs, _ = env.reset(seed=200001)
    xy, yaw = env.unwrapped_modo.backend.get_target_pose()
    np.testing.assert_allclose(obs["environment_state"][11:], [xy[0], xy[1], yaw], atol=1e-6)
    env.close()


@pytest.mark.parametrize("task", ["ModoPushU-v0", "ModoPickPlace-v1"])
def test_check_env_and_envhub(task):
    env = make_env(task, obs_type="environment_state_agent_pos")
    check_env(env, skip_render_check=True)
    env.close()
    out = envhub.make_env(n_envs=2, task=task, obs_type="environment_state_agent_pos")
    vec = out[task][0]
    obs, _ = vec.reset(seed=0)
    assert obs["agent_pos"].shape[0] == 2
    vec.close()


def test_bad_task_and_action_mode():
    with pytest.raises(ValueError):
        make_env("ModoPushX-v0")
    with pytest.raises(ValueError):
        make_env("ModoPickPlace-v1", action_mode="absolute")
