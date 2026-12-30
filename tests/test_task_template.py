# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The task template registers, resets, steps, is solved by its expert and runs an oracle fidelity job (issue #447)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import pytest

TEMPLATE = Path(__file__).resolve().parents[1] / "examples" / "task_template"


@pytest.fixture(scope="module")
def push_bar():
    sys.path.insert(0, str(TEMPLATE))
    try:
        import push_bar as mod
        yield mod
    finally:
        sys.path.remove(str(TEMPLATE))


def test_registers_resets_and_steps(push_bar):
    from modo_sim.env import scene_path

    assert push_bar.ENV_ID in gym.registry
    assert scene_path(push_bar.ENV_ID) == str(push_bar.SCENE)
    env = gym.make(push_bar.ENV_ID, obs_mode="state")
    obs, _ = env.reset(seed=0)
    assert obs["state"].shape == (11,) and np.all(np.isfinite(obs["state"]))
    obs2, _, _, _, info = env.step(np.zeros(2, np.float32))
    assert 0.0 <= info["coverage"] <= 1.0
    assert env.unwrapped.success_coverage == push_bar.SUCCESS_COVERAGE
    env.close()


def test_expert_solves_the_task(push_bar):
    env = gym.make(push_bar.ENV_ID, obs_mode="state")
    obs, _ = env.reset(seed=0)
    expert = push_bar.make_expert(env)
    for _ in range(push_bar.MAX_STEPS):
        obs, _, terminated, truncated, info = env.step(expert(obs))  # the expert reads the state dict
        if terminated or truncated:
            break
    assert terminated and info["coverage"] >= push_bar.SUCCESS_COVERAGE
    env.close()


def test_short_oracle_fidelity_job(push_bar):
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark("oracle", env_id=push_bar.ENV_ID, expert_eps=(0.0, 0.5), seeds=2, horizon=30,
                        bootstrap=0, verbose=False)
    assert res["summary"]["env_id"] == push_bar.ENV_ID
    rows = {r["policy"]: r for r in res["policies"]}
    assert set(rows) == {"expert_eps0", "expert_eps0.5", "random", "hold"}
    # Without random actions the oracle replays physics exactly.
    assert rows["expert_eps0"]["wm_final_coverage_per_seed"] == rows["expert_eps0"]["gt_final_coverage_per_seed"]
    assert all(math.isfinite(v) for r in rows.values() for v in r["wm_final_coverage_per_seed"])
