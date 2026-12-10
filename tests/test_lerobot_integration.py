# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot integration: observation keys, action convention, success, EnvHub entry point.

Runs without LeRobot; the test that drives the env through LeRobot itself is skipped
unless ``lerobot`` is installed.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import modo_sim.integrations.lerobot as ml
from modo_sim.experts import PushTExpert

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("obs_type", ml.OBS_TYPES)
def test_observation_keys_match_declared_features(obs_type: str) -> None:
    env = ml.make_env(obs_type=obs_type)
    try:
        obs, info = env.reset(seed=0)
        assert set(obs) == set(env.observation_space.spaces)
        assert env.observation_space.contains(obs)
        lerobot_key = {"pixels": "observation.image", "agent_pos": "observation.state",
                       "environment_state": "observation.environment_state"}
        shapes = {lerobot_key[k]: v.shape for k, v in obs.items()}
        features = ml.sim_settings(gym_kwargs={"obs_type": obs_type})["features"]
        assert shapes == {k: v for k, v in features.items() if k != "action"}
        if "pixels" in obs:
            assert obs["pixels"].dtype == np.uint8 and obs["pixels"].shape == (128, 128, 3)
        if "agent_pos" in obs:
            assert obs["agent_pos"].dtype == np.float32
        *_, info = env.step(np.zeros(2, np.float32))
        assert isinstance(info["is_success"], bool)
        assert set(info["metrics"]) == {"coverage", "iou"}
    finally:
        env.close()


def test_check_env_and_lerobot_attributes() -> None:
    env = ml.make_env(obs_type="environment_state_agent_pos")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(env, skip_render_check=True)
        assert env.task == "ModoPushT-v0"
        assert env.task_description == ml.TASK_DESCRIPTION
        assert env._max_episode_steps == 300
        assert env.metadata["render_fps"] == ml.FPS == 50
        assert env.action_space.shape == (2,)
    finally:
        env.close()
    wrapped = gym.make(ml.GYM_ID, obs_type="environment_state_agent_pos")
    try:
        assert wrapped.get_wrapper_attr("_max_episode_steps") == 300
    finally:
        wrapped.close()


def test_state_matches_modo_state_and_position_replay_reproduces_expert() -> None:
    """Delta-mode expert actions, converted as the exporter does, replay exactly in the LeRobot env."""
    base = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    env = ml.make_env(obs_type="environment_state_agent_pos", action_mode="position")
    try:
        obs_b, _ = base.reset(seed=4)
        obs, _ = env.reset(seed=4)
        np.testing.assert_array_equal(obs["environment_state"], obs_b["state"])
        np.testing.assert_array_equal(obs["agent_pos"], obs_b["state"][:2])
        expert = PushTExpert(base.backend)
        for _ in range(60):
            delta = expert(obs_b)
            position = base.backend.delta_to_position(obs_b["state"][:2], delta)
            obs_b, _, term_b, _, info_b = base.step(delta)
            obs, _, term, _, info = env.step(position)
            assert term == term_b and info["is_success"] == info_b["is_success"]
            if term:
                break
        np.testing.assert_allclose(obs["environment_state"], obs_b["state"], atol=1e-4)
        assert info["coverage"] == pytest.approx(info_b["coverage"], abs=1e-3)
    finally:
        base.close()
        env.close()


def test_truncates_at_episode_length() -> None:
    env = ml.make_env(obs_type="environment_state_agent_pos", episode_length=3)
    try:
        env.reset(seed=0)
        flags = [env.step(np.zeros(2, np.float32))[3] for _ in range(3)]
        assert flags == [False, False, True]
    finally:
        env.close()


def test_rejects_unknown_options() -> None:
    with pytest.raises(ValueError):
        ml.make_env(obs_type="state")
    with pytest.raises(ValueError):
        ml.make_env(task="PushT-v0")
    with pytest.raises(ValueError):
        ml.sim_settings(action_mode="joint")


def test_delta_mode_settings() -> None:
    settings = ml.sim_settings(action_mode="delta")
    assert settings["control_mode"] == "delta"
    assert settings["action_names"] == ("dx", "dy")
    assert ml.sim_settings()["control_mode"] == "position"


def test_exporter_features_match_env_conventions() -> None:
    exporter = _load(REPO / "scripts" / "export_lerobot.py", "modo_export_lerobot")
    features = exporter.features(128, 128)
    assert exporter.FPS == ml.FPS
    assert exporter.TASK == ml.TASK_DESCRIPTION
    assert tuple(features["observation.state"]["names"]) == ml.STATE_NAMES
    assert tuple(features["observation.environment_state"]["names"]) == ml.ENV_STATE_NAMES
    assert tuple(features["action"]["names"]) == ml.ACTION_NAMES["position"]
    declared = ml.lerobot_features("pixels_environment_state_agent_pos")
    for key, shape in declared.items():
        assert tuple(features[key]["shape"]) == shape
    pixels_only = exporter.features(128, 128, env_state=False)
    assert set(pixels_only) == set(features) - {"observation.environment_state"}
    for key, shape in ml.lerobot_features("pixels_agent_pos").items():
        assert tuple(pixels_only[key]["shape"]) == shape


def test_envhub_entry_point() -> None:
    hub = _load(ml.envhub_path() / "env.py", "modo_envhub_env")
    assert set(hub.LEROBOT_SIM) <= {"fps", "control_mode", "semantics", "state_names", "action_names", "robot_type"}
    assert hub.sim_settings("ModoPushT-v0", obs_type="environment_state_agent_pos")["fps"] == 50
    envs = hub.make_env(n_envs=2, obs_type="environment_state_agent_pos")
    vec = envs["ModoPushT-v0"][0]
    try:
        obs, _ = vec.reset(seed=[0, 1])
        assert obs["agent_pos"].shape == (2, 2)
        *_, info = vec.step(np.zeros((2, 2), np.float32))
        assert info["is_success"].shape == (2,)
    finally:
        vec.close()


def test_runs_inside_lerobot() -> None:
    """Build the env with LeRobot's own factory (EnvHub path); skipped without LeRobot."""
    pytest.importorskip("lerobot.envs")
    from lerobot.envs import make_env
    from lerobot.envs.configs import HubEnvConfig

    cfg = HubEnvConfig(
        hub_path=str(ml.envhub_path()),
        trust_remote_code=True,
        make_env_kwargs={"obs_type": "pixels_agent_pos"},
    )
    vec = make_env(cfg, n_envs=1, use_async_envs=False)["ModoPushT-v0"][0]
    try:
        obs, _ = vec.reset(seed=0)
        assert obs["observation.image"].shape == (1, 128, 128, 3)
        assert obs["observation.state"].shape == (1, 2)
        *_, info = vec.step(np.zeros((1, 2), np.float32))
        assert not bool(info["is_success"][0])
        assert vec.call("task_description")[0] == ml.TASK_DESCRIPTION
    finally:
        vec.close()
