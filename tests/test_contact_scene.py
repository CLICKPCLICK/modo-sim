# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTContact-v0: Push-T with elliptic friction cones and torsional friction."""

import importlib.util
from pathlib import Path
import sys
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def test_contact_scene_has_the_richer_contact_model() -> None:
    env = gym.make("ModoPushTContact-v0", obs_mode="state")
    m = env.unwrapped.backend.model
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio == 10
    for name in ("t_block_bar", "t_block_stem", "pusher_geom"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert m.geom_condim[gid] == 4 and m.geom_friction[gid][1] == pytest.approx(0.02)
    env.close()


def test_contact_env_passes_the_gymnasium_checker() -> None:
    env = gym.make("ModoPushTContact-v0", obs_mode="state")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    ref = gym.make("ModoPushT-v0", obs_mode="state")
    assert env.observation_space == ref.observation_space and env.action_space == ref.action_space
    env.close()
    ref.close()


def test_contact_env_is_deterministic() -> None:
    def roll() -> np.ndarray:
        env = gym.make("ModoPushTContact-v0", obs_mode="state")
        obs, _ = env.reset(seed=123)
        rng = np.random.default_rng(0)
        out = [obs["state"]]
        for _ in range(60):
            obs, *_ = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
            out.append(obs["state"])
        env.close()
        return np.stack(out)

    np.testing.assert_array_equal(roll(), roll())


def test_old_push_t_scene_is_untouched() -> None:
    """The contact model lives only in the new scene: Push-T keeps pyramidal cones and condim 3."""
    env = gym.make("ModoPushT-v0", obs_mode="state")
    m = env.unwrapped.backend.model
    assert m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert all(int(c) == 3 for c in m.geom_condim)
    env.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="expert success is checked on Linux only")
@pytest.mark.parametrize("seed", [200002, 200004])
def test_expert_solves_contact_scene(seed: int) -> None:
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushTContact-v0", obs_mode="state")
    obs, info = env.reset(seed=seed)
    expert = PushTExpert(env.unwrapped.backend)
    for _ in range(300):
        obs, _, terminated, truncated, info = env.step(expert(obs))
        if terminated or truncated:
            break
    env.close()
    assert info["is_success"]


def test_contact_dataset_writes_the_push_t_format(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("mcd", ROOT / "training" / "make_contact_dataset.py")
    mcd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcd)
    mcd.MAX_STEPS["random"] = 15  # keep the test short
    meta = mcd.write_split("random", 1, 7, tmp_path / "r", workers=1)
    from modo_sim.data import episode_path, load_episode

    ep = load_episode(episode_path(tmp_path / "r", 7))
    assert set(ep) == {"rgb", "state", "action", "reward", "coverage", "success", "seed"}
    assert ep["rgb"].shape == (16, 128, 128, 3) and ep["rgb"].dtype == np.uint8
    assert ep["state"].shape == (16, 11) and ep["action"].shape == (15, 2) and int(ep["seed"]) == 7
    assert meta["env_id"] == "ModoPushTContact-v0" and (tmp_path / "r" / "metadata.json").exists()
