# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""obs_mode='rgb_gs' (issue #163): Push-T frames from a fitted 3DGS scene, on CPU with a tiny synthetic scene."""

from __future__ import annotations

import numpy as np
import pytest

from modo_sim.env.base_env import ModoPushTEnv

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tiny_scene(tmp_path_factory):
    from modo_sim.physics.mujoco_backend import MujocoBackend
    from modo_sim.render.gs_renderer import procedural_scene, write_ply

    backend = MujocoBackend()
    path = tmp_path_factory.mktemp("gs") / "tiny.ply"
    write_ply(procedural_scene(backend, spacing=0.02), path)   # a coarse cloud: a few hundred Gaussians
    return path


def test_rgb_gs_frames_follow_the_block(tiny_scene):
    env = ModoPushTEnv(obs_mode="rgb_gs", gs_scene=tiny_scene)
    try:
        assert env.observation_space["rgb"].shape == (128, 128, 3)
        obs, _ = env.reset(seed=3)
        assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].dtype == np.uint8
        assert env.observation_space.contains(obs)
        first = obs["rgb"].copy()
        b = env.backend
        xy, yaw, _ = b.get_t_block_state()
        b.set_start_pose(-xy[0], -xy[1], yaw + 1.0, 0.25, 0.25)
        moved = env._get_obs()["rgb"]
        assert np.abs(moved.astype(int) - first.astype(int)).mean() > 1.0   # the rendered block moved
        obs, *_ = env.step(env.action_space.sample())
        assert obs["rgb"].shape == (128, 128, 3)
    finally:
        env.close()


def test_default_rendering_unchanged():
    a, b = ModoPushTEnv(), ModoPushTEnv()
    try:
        assert type(a.renderer).__name__ == "MuJoCoRenderer"
        assert np.array_equal(a.reset(seed=1)[0]["rgb"], b.reset(seed=1)[0]["rgb"])
    finally:
        a.close()
        b.close()


def test_clear_errors(tiny_scene, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs gs_scene"):
        ModoPushTEnv(obs_mode="rgb_gs")
    with pytest.raises(FileNotFoundError):
        ModoPushTEnv(obs_mode="rgb_gs", gs_scene=tmp_path / "missing.ply")
    import builtins

    real_import = builtins.__import__

    def no_torch(name, *args, **kw):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    with pytest.raises(ImportError, match="PyTorch"):
        ModoPushTEnv(obs_mode="rgb_gs", gs_scene=tiny_scene)


def test_gym_make_passes_the_scene(tiny_scene):
    import gymnasium as gym

    import modo_sim  # noqa: F401

    env = gym.make("ModoPushT-v0", obs_mode="rgb_gs", gs_scene=str(tiny_scene))
    try:
        assert env.reset(seed=0)[0]["rgb"].shape == (128, 128, 3)
    finally:
        env.close()
