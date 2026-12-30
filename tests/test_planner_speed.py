# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The planner's faster hot paths give exactly the old results (issue #444).

The old implementations of ``MujocoBackend.apply_action`` and ``PushTExpert._goto`` are kept here. Each test runs
the planner with the new code and again with the old code patched in, and compares every action and state bit for
bit, so the check holds on any platform and MuJoCo version.
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401  (registers the environments)
from modo_sim.experts import PushTExpert
from modo_sim.physics.mujoco_backend import MujocoBackend


def _old_apply_action(self, action, data=None, mode="delta"):
    d = self.data if data is None else data
    act = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
    if mode == "position":
        d.ctrl[0] = float(act[0] * self.workspace_limit)
        d.ctrl[1] = float(act[1] * self.workspace_limit)
        return
    if mode != "delta":
        raise ValueError(mode)
    curr_px = float(d.qpos[self._qpos_idx["pusher_x"]])
    curr_py = float(d.qpos[self._qpos_idx["pusher_y"]])
    d.ctrl[0] = float(np.clip(curr_px + act[0] * self.action_scale, -self.workspace_limit, self.workspace_limit))
    d.ctrl[1] = float(np.clip(curr_py + act[1] * self.action_scale, -self.workspace_limit, self.workspace_limit))


def _old_goto(self, d, waypoint, acts, max_steps=40, tol=0.006):
    lim = self.b.workspace_limit - 0.01
    waypoint = np.clip(waypoint, -lim, lim)
    for _ in range(max_steps):
        delta = waypoint - self._pusher(d)
        if np.linalg.norm(delta) < tol:
            return True
        a = np.clip(delta / self.b.action_scale, -1.0, 1.0)
        acts.append(a)
        self.b.step(a, n_substeps=self.n_substeps, data=d)
    return False


def _episode(env_id: str, seed: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    env = gym.make(env_id, obs_mode="state")
    obs, _ = env.reset(seed=seed)
    expert = PushTExpert(env.unwrapped.backend)
    acts, states = [], []
    for _ in range(steps):
        a = expert(obs)
        obs, *_ = env.step(a)
        acts.append(a)
        states.append(obs["state"])
    env.close()
    return np.array(acts), np.array(states)


@pytest.mark.parametrize("env_id, seed", [("ModoPushT-v0", 0), ("ModoPushL-v0", 2)])
def test_planner_is_bit_identical_to_the_old_code(env_id, seed, monkeypatch):
    new = _episode(env_id, seed, 60)
    monkeypatch.setattr(MujocoBackend, "apply_action", _old_apply_action)
    monkeypatch.setattr(PushTExpert, "_goto", _old_goto)
    old = _episode(env_id, seed, 60)
    assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])


def test_apply_action_matches_np_clip_on_edge_values():
    b = MujocoBackend()
    rng = np.random.default_rng(0)
    actions = [rng.uniform(-3, 3, 2) for _ in range(200)]
    actions += [np.array(v) for v in ([1.0, -1.0], [0.0, -0.0], [np.inf, -np.inf], [np.nan, 0.5], [1e300, -1e-300])]
    d_new, d_old = mujoco.MjData(b.model), mujoco.MjData(b.model)
    for mode in ("delta", "position"):
        for a in actions:
            for px in (0.0, 0.3, -0.31):
                d_new.qpos[b._qpos_idx["pusher_x"]] = d_old.qpos[b._qpos_idx["pusher_x"]] = px
                b.apply_action(a, data=d_new, mode=mode)
                _old_apply_action(b, a, data=d_old, mode=mode)
                assert np.array_equal(d_new.ctrl[:2], d_old.ctrl[:2], equal_nan=True), (mode, a, px)
