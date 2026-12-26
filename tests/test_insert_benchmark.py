# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoInsert-v0 as a benchmark task: the controller family, its threshold, and expert data."""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401
from modo_sim.bench.metrics import SUCCESS_COVERAGE, TASK_SUCCESS_COVERAGE, success_coverage
from modo_sim.bench.policies import STATEFUL_KINDS, make_policy
from modo_sim.env.insert import InsertExpert
from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH

ROOT = Path(__file__).resolve().parents[1]


def test_bench_controller_acts_like_the_env_expert():
    env = gym.make("ModoInsert-v0", obs_mode="state")
    obs, _ = env.reset(seed=3)
    expert = InsertExpert(env)
    pol = make_policy(("insertctl", 0.0), INSERT_SCENE_PATH)
    pol.reset(3)
    b = env.unwrapped.backend
    for _ in range(40):
        s = obs["state"].astype(np.float64)
        d_env = expert(obs)
        target = pol([obs["state"]])                               # absolute, normalised position action
        d_pol = (target * b.workspace_limit - s[:2]) / b.action_scale
        np.testing.assert_allclose(np.clip(d_pol, -1, 1), d_env, atol=1e-4)
        obs, *_ = env.step(d_env)
    env.close()


def test_controller_noise_is_seeded_and_named():
    a, b = make_policy(("insertctl", 0.5)), make_policy(("insertctl", 0.5))
    a.reset(7)
    b.reset(7)
    s = np.zeros(11, np.float32)
    s[6] = 1.0
    s[5] = 0.1
    assert all(np.array_equal(a([s]), b([s])) for _ in range(20))
    assert a.name == "insertctl_eps0.5" and "insertctl" in STATEFUL_KINDS
    assert a.fingerprint != a.name                              # scripted: its source code is part of the cache key


def test_task_threshold_is_the_calibrated_one():
    d = json.loads((ROOT / "research/results/analysis/insert_success_threshold.json").read_text())
    assert d["first_seed"] + d["episodes_per_policy"] < 200_000              # training seeds only
    assert TASK_SUCCESS_COVERAGE["ModoInsert-v0"] == d["chosen_threshold"]
    assert success_coverage("ModoInsert-v0") == d["chosen_threshold"]
    assert success_coverage("ModoPushT-v0") == SUCCESS_COVERAGE == success_coverage(None)


def test_expert_data_on_insert_uses_the_insert_expert(tmp_path):
    from modo_sim.data import collect_episode

    ep, stats = collect_episode(3, policy="expert", max_steps=200, env_id="ModoInsert-v0")
    assert ep["state"].shape[1] == 11 and len(ep["action"]) <= 200
    assert stats.success                                        # seed 3 inserts within 200 steps
