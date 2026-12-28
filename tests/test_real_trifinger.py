# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TriFinger push datasets into RealEpisode (issue #400), on a fixture with the dataset's structure: no download."""
import importlib
import subprocess
import sys

import numpy as np
import pytest
from gymnasium import spaces

from modo_sim.real import read_episodes, write_episodes
from modo_sim.real import trifinger as tf


def _box(*shape):
    return spaces.Box(-10.0, 10.0, shape=shape, dtype=np.float32)


def _push_space():
    """The push observation space as trifinger_rl_datasets 1.0.3 builds it (keys sorted at every level)."""
    goal = spaces.Dict({"object_position": _box(3)})
    return spaces.Dict({
        "achieved_goal": goal,
        "action": _box(9),
        "camera_observation": spaces.Dict({"confidence": _box(1), "delay": _box(1), "object_keypoints": _box(8, 3),
                                           "object_orientation": _box(4), "object_position": _box(3)}),
        "desired_goal": goal,
        "robot_observation": spaces.Dict({"fingertip_force": _box(3), "fingertip_position": _box(3, 3),
                                          "fingertip_velocity": _box(3, 3), "position": _box(9),
                                          "robot_id": _box(1), "torque": _box(9), "velocity": _box(9)}),
    })


def _sample_obs(rng, cube, goal):
    space = _push_space()
    d = space.sample()
    d["achieved_goal"]["object_position"] = np.asarray(cube, np.float32)
    d["camera_observation"]["object_position"] = np.asarray(cube, np.float32)
    d["desired_goal"]["object_position"] = np.asarray(goal, np.float32)
    return spaces.flatten(space, d), d


def _fixture(lens=(5, 4, 6), tail=2, success=(True, False, True)):
    """Flat arrays with three episodes ending in a timeout and ``tail`` steps of a cut fourth one."""
    rng = np.random.default_rng(0)
    obs, dicts, to = [], [], []
    for n, ok in zip(lens, success):
        goal = rng.uniform(-0.1, 0.1, 3)
        for i in range(n):
            last = i == n - 1
            cube = goal + (np.array([0.01, 0, 0]) if ok else np.array([0.05, 0, 0])) if last else rng.uniform(-0.1, 0.1, 3)
            o, d = _sample_obs(rng, cube, goal)
            obs.append(o)
            dicts.append(d)
            to.append(last)
    for _ in range(tail):
        o, d = _sample_obs(rng, rng.uniform(-0.1, 0.1, 3), [0, 0, 0])
        obs.append(o)
        dicts.append(d)
        to.append(False)
    n = len(obs)
    data = {"observations": np.array(obs, np.float32), "actions": rng.normal(size=(n, 9)).astype(np.float32),
            "rewards": rng.uniform(0, 1, n).astype(np.float32), "timeouts": np.array(to)}
    return data, dicts


def test_layout_matches_gymnasium_flattening():
    assert tf.OBS_DIM == 97 and spaces.flatdim(_push_space()) == 97
    data, dicts = _fixture()
    dec = tf.decode(data["observations"])
    for i, d in enumerate(dicts):
        for name, _ in tf.PUSH_LAYOUT:
            outer, _, inner = name.partition("/")
            expected = d[outer][inner] if inner else d[outer]
            np.testing.assert_array_equal(dec[name][i], expected)
    assert dec["camera_observation/object_keypoints"].shape == (len(dicts), 8, 3)
    with pytest.raises(ValueError, match="97"):
        tf.decode(np.zeros((2, 96)))


def test_split_counts_shapes_and_success():
    data, _ = _fixture()
    eps = tf.to_episodes(data, "trifinger-cube-push-real-expert-v0")
    assert len(eps) == 3
    assert [e.steps for e in eps] == [5, 4, 6]
    assert [e.observations["obs"].shape for e in eps] == [(5, 97), (4, 97), (6, 97)]
    assert all(e.actions.shape[1] == 9 and e.observations["reward"].shape == (e.steps,) for e in eps)
    assert [e.success for e in eps] == [True, False, True]
    assert [round(e.metadata["final_goal_distance_m"], 4) for e in eps] == [0.01, 0.05, 0.01]
    assert eps[-1].metadata["dropped_trailing_steps"] == 2
    assert [e.metadata["first_step"] for e in eps] == [0, 5, 9]
    e = eps[1]
    np.testing.assert_allclose(e.start_state["object_position"], tf.decode(e.observations["obs"][0])["camera_observation/object_position"])
    assert len(e.final_pose) == 7 and e.score is None and e.rate_hz == 50.0
    assert e.robot == "trifinger-pro" and e.licence == "CC BY 4.0" and "10.17617/3.DXZ7TL" in e.citation
    np.testing.assert_allclose(e.metadata["return"], data["rewards"][5:9].sum(), rtol=1e-6)


def test_simulated_datasets_are_marked_and_ids_follow_the_range():
    data, _ = _fixture(tail=0)
    eps = tf.to_episodes(data, "trifinger-cube-push-sim-mixed-v0", first_step=1500)
    assert all(e.robot == "trifinger-pro (simulated)" and not e.metadata["real_robot"] for e in eps)
    assert eps[0].episode_id == "trifinger-cube-push-sim-mixed-v0/000001500"


def test_records_round_trip(tmp_path):
    data, _ = _fixture()
    eps = tf.to_episodes(data, "trifinger-cube-push-real-mixed-v0")
    write_episodes(tmp_path, eps, converter="modo_sim.real.trifinger")
    back = read_episodes(tmp_path)
    assert [b.meta() for b in back] == [e.meta() for e in eps]
    np.testing.assert_array_equal(back[2].observations["obs"], eps[2].observations["obs"])


def test_input_checks():
    data, _ = _fixture()
    bad = dict(data, actions=data["actions"][:, :8])
    with pytest.raises(ValueError, match="actions"):
        tf.to_episodes(bad, "x")
    with pytest.raises(ValueError, match="one row per step"):
        tf.to_episodes(dict(data, timeouts=data["timeouts"][:-1]), "x")
    with pytest.raises(ValueError, match="push dataset"):
        tf.load_zarr("nowhere", "trifinger-cube-lift-real-expert-v0")
    assert tf.episode_bounds(np.zeros(4, bool)) == ([], 4)


def test_eight_push_datasets_are_known():
    assert len(tf.PUSH_DATASETS) == 8
    assert "trifinger-cube-push-real-weak-n-expert-v0" in tf.PUSH_DATASETS


def test_zarr_store_round_trip(tmp_path):
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("lmdb")
    if not hasattr(zarr, "LMDBStore"):
        pytest.skip("zarr 3 has no LMDBStore")
    data, _ = _fixture()
    path = tmp_path / "trifinger-cube-push-real-expert-v0.zarr"
    store = zarr.LMDBStore(str(path))
    root = zarr.group(store=store)
    for k, v in data.items():
        root.create_dataset(k, data=v)
    store.close()
    eps = tf.load_zarr(path, "trifinger-cube-push-real-expert-v0", rng=(5, len(data["timeouts"])))
    assert [e.steps for e in eps] == [4, 6] and eps[0].metadata["first_step"] == 5


def test_import_does_not_need_the_extra():
    code = ("import sys; sys.modules['zarr'] = None; sys.modules['lmdb'] = None; "
            "import modo_sim, modo_sim.real, modo_sim.real.trifinger")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert importlib.import_module("modo_sim.real.trifinger").OBS_DIM == 97
