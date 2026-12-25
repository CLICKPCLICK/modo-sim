# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The benchmark follows ModoPushTGoal-v0's drawn target: physics, planners, oracle and score agree (issue #102)."""

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.bench import fidelity as fb

GOAL = "ModoPushTGoal-v0"


def test_episode_target_is_the_drawn_one_and_none_elsewhere():
    env = gym.make(GOAL, obs_mode="state").unwrapped
    _, info = env.reset(seed=200001)
    env.close()
    t = fb.episode_target(GOAL, 200001)
    assert np.allclose(t, info["target_pose"], atol=1e-6)
    assert t != fb.episode_target(GOAL, 200002)
    assert fb.episode_target("ModoPushT-v0", 200001) is None


@pytest.mark.parametrize("spec", [("expert", 0.0), ("cem", 0.0), ("mpc", 8, 6)])
def test_planner_copies_plan_towards_the_drawn_target(spec):
    pol = fb.make_policy(spec)
    t = fb.episode_target(GOAL, 200003)
    fb.reset_policy(pol, 200003, t)
    for b in fb._planner_backends(pol):
        xy, yaw = b.get_target_pose()
        assert np.allclose([*xy, yaw], t, atol=1e-5)
    assert fb._planner_backends(pol)


def test_coverage_of_matches_the_environment():
    env = gym.make(GOAL, obs_mode="state").unwrapped
    obs, info = env.reset(seed=200004)
    s = obs["state"]
    c = fb.coverage_of(fb.MujocoBackend(), s[4:6], float(np.arctan2(s[7], s[6])), fb.episode_target(GOAL, 200004))
    env.close()
    assert c == pytest.approx(info["coverage"], abs=1e-6)


@pytest.mark.parametrize("batch", [False, True])
def test_true_velocity_oracle_repeats_physics_on_the_goal_task(batch):
    r = fb.run_benchmark("oracle-true-velocity", expert_eps=(0.0,), seeds=2, horizon=40, bootstrap=0,
                         env_id=GOAL, batch=batch)
    for p in r["policies"]:
        assert p["gt_final_coverage_per_seed"] == pytest.approx(p["wm_final_coverage_per_seed"], abs=1e-9), p["policy"]


def test_batch_and_single_agree_on_the_goal_task():
    a = fb.run_benchmark("oracle", expert_eps=(0.5,), seeds=2, horizon=30, bootstrap=0, env_id=GOAL, batch=False)
    b = fb.run_benchmark("oracle", expert_eps=(0.5,), seeds=2, horizon=30, bootstrap=0, env_id=GOAL, batch=True)
    for pa, pb in zip(a["policies"], b["policies"]):
        assert pa["gt_final_coverage_per_seed"] == pb["gt_final_coverage_per_seed"]
        assert pa["wm_final_coverage_per_seed"] == pytest.approx(pb["wm_final_coverage_per_seed"], abs=1e-9)
