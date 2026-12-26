# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTPatches-v0 [EXPERIMENTAL]: Push-T with a high- and a low-friction table patch (issue #266)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.env import scene_path
from modo_sim.physics.mujoco_backend import MujocoBackend

ENV = "ModoPushTPatches-v0"


def _place(b, x, y=0.0, yaw=0.0, vx=0.0):
    q, v = b._qpos_idx, b._dof_idx
    b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]], b.data.qpos[q["t_yaw"]] = x, y, yaw
    b.data.qpos[q["pusher_x"]], b.data.qpos[q["pusher_y"]] = 0.0, -0.28        # pusher out of the way
    b.data.qvel[:] = 0.0
    b.data.qvel[v["t_x"]] = vx
    b.data.ctrl[:] = [0.0, -0.28]


def test_documented_layout_and_factors():
    b = MujocoBackend(xml_path=scene_path(ENV))
    layout = sorted((tuple(np.round(c, 3)), tuple(np.round(h, 3)), f) for c, h, f in b.friction_patches)
    assert layout == [((-0.22, 0.0), (0.08, 0.3), 3.0), ((0.22, 0.0), (0.08, 0.3), 0.25)]
    for x, want in ((-0.22, 3.0), (0.0, 1.0), (0.22, 0.25)):
        _place(b, x)
        assert b.patch_friction_scale() == pytest.approx(want)
    _place(b, 0.14)                                    # straddling the low patch's edge
    assert 0.25 < b.patch_friction_scale() < 1.0


def test_other_scenes_are_unchanged():
    b = MujocoBackend()
    assert b.friction_patches == [] and b.patch_friction_scale() == 1.0
    before = b.model.dof_frictionloss.copy()
    for _ in range(5):
        b.step(np.array([0.5, 0.5]))
    assert np.array_equal(b.model.dof_frictionloss, before)


def _slide(x):
    b = MujocoBackend(xml_path=scene_path(ENV))
    _place(b, x, vx=0.4)
    for _ in range(10):
        b.step(np.zeros(2))
    return b.data.qpos[b._qpos_idx["t_x"]] - x


def test_the_block_slides_farther_on_the_low_patch():
    low, plain, high = _slide(0.20), _slide(-0.05), _slide(-0.24)
    assert low > plain > high >= 0.0, (low, plain, high)


def test_environment_and_track():
    env = gym.make(ENV, obs_mode="state")
    obs, _ = env.reset(seed=0)
    assert obs["state"].shape == (11,) and env.spec.max_episode_steps == 300
    for _ in range(3):
        obs, *_ = env.step(env.action_space.sample())
    env.close()
    assert str(scene_path(ENV)).endswith("push_t_patches.xml")
    from modo_sim import cli

    tracks = cli.tracks_for(ENV)
    assert {"quick", "mixed", "patches"} <= set(tracks) and cli.TRACK_ENV["patches"] == ENV
    assert tracks["patches"]["about"].startswith("[EXPERIMENTAL]")


def test_patches_are_drawn_on_the_table():
    pytest.importorskip("mujoco")
    env = gym.make(ENV, obs_mode="rgb_state")
    try:
        obs, _ = env.reset(seed=0)
    except Exception as e:  # no offscreen renderer
        pytest.skip(f"no renderer: {e}")
    rgb = obs["rgb"].astype(int)
    env.close()
    west, east = rgb[20:28, 24:30].mean((0, 1)), rgb[20:28, 98:104].mean((0, 1))   # x = -0.22 and 0.22 m
    assert west[0] > west[2] + 30 and east[0] > east[2] + 40        # brown and sand yellow, not table grey
