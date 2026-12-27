# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushShape-v0 [EXPERIMENTAL]: generated polyomino blocks (issue #168)."""
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.env.push_shape import CELL, MAX_CELLS, MIN_CELLS, cell_centres, polyomino, scene_file, scene_xml


def _connected(cells):
    cells = set(cells)
    seen, todo = set(), [next(iter(cells))]
    while todo:
        x, y = todo.pop()
        if (x, y) in seen:
            continue
        seen.add((x, y))
        todo += [c for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if c in cells]
    return seen == cells


def test_shapes_are_deterministic_connected_polyominoes():
    shapes = [polyomino(k) for k in range(50)]
    assert shapes == [polyomino(k) for k in range(50)]
    for s in shapes:
        assert MIN_CELLS <= len(s) <= MAX_CELLS and len(set(s)) == len(s) and _connected(s)
        assert min(x for x, _ in s) == 0 and min(y for _, y in s) == 0
    assert len({tuple(s) for s in shapes}) > 30                        # many different shapes
    assert {len(s) for s in shapes} == {4, 5, 6}
    np.testing.assert_allclose(cell_centres(shapes[0]).mean(0), 0, atol=1e-12)
    assert scene_xml(7) == scene_xml(7) and scene_xml(7) != scene_xml(8)


def test_scene_file_is_cached(tmp_path):
    a = scene_file(3, tmp_path)
    mtime = a.stat().st_mtime_ns
    assert scene_file(3, tmp_path) == a and a.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("shape_seed", [0, 5])
@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
def test_check_env_passes(shape_seed, obs_mode, tmp_path):
    env = gym.make("ModoPushShape-v0", shape_seed=shape_seed, obs_mode=obs_mode, shape_cache=tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("shape_seed", [0, 1, 2, 3, 4, 11])
def test_block_on_the_target_has_coverage_one(shape_seed, tmp_path):
    env = gym.make("ModoPushShape-v0", shape_seed=shape_seed, obs_mode="state", shape_cache=tmp_path).unwrapped
    env.reset(seed=200000)
    b = env.backend
    n = len(polyomino(shape_seed))
    assert len(b.t_boxes) == n and b.t_area == pytest.approx(n * CELL * CELL)
    g_xy, g_yaw = b.get_target_pose()
    q = b._qpos_idx
    b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]], b.data.qpos[q["t_yaw"]] = g_xy[0], g_xy[1], g_yaw
    mujoco.mj_forward(b.model, b.data)
    _, done, info = env._compute_metrics_and_reward()
    assert info["coverage"] == pytest.approx(1.0) and done and info["shape_seed"] == shape_seed
    b.data.qpos[q["t_x"]] += 0.03
    mujoco.mj_forward(b.model, b.data)
    assert env._compute_metrics_and_reward()[2]["coverage"] < 1.0
    env.close()


def test_expert_solves_a_generated_shape(tmp_path):
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushShape-v0", shape_seed=2, obs_mode="state", shape_cache=tmp_path)
    obs, _ = env.reset(seed=200000)
    ex = PushTExpert(env.unwrapped.backend)
    ex.reset()
    for _ in range(300):
        obs, _, term, _, info = env.step(ex(obs))
        if term:
            break
    assert info["is_success"]
    env.close()


def test_rejects_xml_path_and_push_t_is_unchanged(tmp_path):
    with pytest.raises(ValueError, match="xml_path"):
        gym.make("ModoPushShape-v0", xml_path="x.xml")
    t = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    assert len(t.backend.t_boxes) == 2                                   # the T keeps its bar and stem
    t.close()
