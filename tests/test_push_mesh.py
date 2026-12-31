# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pushing tasks built from a mesh (issue #458)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

from modo_sim.env import push_mesh
from modo_sim.env.push_mesh import (
    PUSHT_TABLE_FRICTION,
    box_mesh,
    build_task,
    footprint_boxes,
    load_task,
    mask_rectangles,
    mesh_volume,
    read_mesh,
    register_mesh_task,
    symmetric_yaw_error,
    symmetry_order,
    write_stl,
)

ROOT = Path(__file__).resolve().parents[1]
BOX = (0.10, 0.05, 0.04)


def _name(tmp_path: Path, stem: str) -> str:
    """Task names are registry ids for the whole test session, so each test's tasks get their own."""
    return stem + str(abs(hash(str(tmp_path))) % 10**8)


def _l_obj(path: Path) -> Path:
    """An L of two touching boxes (10 x 3 cm and 3 x 7 cm, 4 cm high), written in millimetres."""
    v1, f1 = box_mesh((0.10, 0.03, 0.04))
    v2, f2 = box_mesh((0.03, 0.07, 0.04))
    v = np.vstack([v1, v2 + [0.0, 0.03, 0.0]]) * 1000
    f = np.vstack([f1, f2 + 8])
    path.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
    return path


@pytest.fixture
def box_task(tmp_path):
    write_stl(tmp_path / "box.stl", *box_mesh(BOX))
    return build_task(tmp_path / "box.stl", tmp_path / "task", name=_name(tmp_path, "TestBox"), mass=0.25, target=(0.02, -0.01, 0.4))


def test_mesh_files_round_trip(tmp_path):
    v, f = box_mesh((0.1, 0.05, 0.04))
    write_stl(tmp_path / "b.stl", v, f)
    v2, f2 = read_mesh(tmp_path / "b.stl")
    assert len(v2) == 8 and len(f2) == 12 and mesh_volume(v2, f2) == pytest.approx(0.1 * 0.05 * 0.04, rel=1e-5)
    tri = v[f]
    ascii_stl = "solid b\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in t)
                                      + "endloop\nendfacet\n" for t in tri) + "endsolid b\n"
    (tmp_path / "a.stl").write_text(ascii_stl)
    v3, f3 = read_mesh(tmp_path / "a.stl")
    assert mesh_volume(v3, f3) == pytest.approx(0.1 * 0.05 * 0.04, rel=1e-9)
    # OBJ with a quad, texture/normal indices and negative (relative) indices
    (tmp_path / "q.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\nf -4 -2 -1\n")
    v4, f4 = read_mesh(tmp_path / "q.obj")
    assert len(v4) == 4 and f4.tolist() == [[0, 1, 2], [0, 2, 3], [0, 2, 3]]
    with pytest.raises(ValueError, match="stl and .obj"):
        read_mesh(tmp_path / "x.ply")


def test_rectangles_tile_the_mask_exactly():
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = rng.random((rng.integers(1, 15), rng.integers(1, 15))) < 0.6
        cover = np.zeros(mask.shape, int)
        for i0, i1, j0, j1 in mask_rectangles(mask):
            cover[j0:j1, i0:i1] += 1
        assert np.array_equal(cover, mask.astype(int))      # every cell once, nothing outside


def test_footprint_and_symmetry(tmp_path):
    boxes, centre = footprint_boxes(*box_mesh(BOX))
    assert len(boxes) == 1 and np.allclose(boxes[0], [0.05, 0.025, 0.05, 0.025]) and np.allclose(centre, [0.05, 0.025])
    square, _ = footprint_boxes(*box_mesh((0.06, 0.06, 0.02)))
    square[:, :2] -= [0.03, 0.03]
    rect = boxes.copy()
    rect[:, :2] -= centre
    lv, lf = read_mesh(_l_obj(tmp_path / "l.obj"))
    lb, lc = footprint_boxes(lv / 1000, lf)
    lb[:, :2] -= lc
    assert symmetry_order(square) == 4 and symmetry_order(rect) == 2 and symmetry_order(lb) == 1
    assert (4 * lb[:, 2] * lb[:, 3]).sum() == pytest.approx(0.10 * 0.03 + 0.03 * 0.07)
    assert symmetric_yaw_error(np.pi + 0.05, 0.0, 2) == pytest.approx(0.05)
    assert symmetric_yaw_error(np.pi + 0.05, 0.0, 1) == pytest.approx(np.pi - 0.05)
    assert symmetric_yaw_error(-np.pi / 2 - 0.1, 0.0, 4) == pytest.approx(0.1)


def test_box_task_scene_physics_and_success_rule(box_task):
    spec, _ = load_task(box_task)
    assert spec["collision"] == "hull" and spec["footprint"]["symmetry_order"] == 2
    assert spec["table_friction"] == pytest.approx(PUSHT_TABLE_FRICTION) and 0.5 < PUSHT_TABLE_FRICTION < 0.6
    env_id = register_mesh_task(box_task)
    assert env_id == spec["env_id"] == f"ModoPushMesh-{spec['name']}-v0" and register_mesh_task(box_task) == env_id
    env = gym.make(env_id, obs_mode="state").unwrapped
    env.reset(seed=200000)
    b = env.backend
    assert b.model.body_mass[b._body_ids["t_block"]] == pytest.approx(0.25, rel=1e-6)
    assert b.t_area == pytest.approx(0.10 * 0.05, rel=1e-5)
    dof = b._dof_idx
    assert b.model.dof_frictionloss[dof["t_x"]] == pytest.approx(PUSHT_TABLE_FRICTION * 0.25 * 9.81)
    g_xy, g_yaw = b.get_target_pose()
    assert np.allclose(g_xy, [0.02, -0.01], atol=1e-6) and g_yaw == pytest.approx(0.4, abs=1e-6)
    q = b._qpos_idx

    def at(dx, dyaw):
        b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]], b.data.qpos[q["t_yaw"]] = g_xy[0] + dx, g_xy[1], g_yaw + dyaw
        mujoco.mj_forward(b.model, b.data)
        return env._compute_metrics_and_reward()

    _, done, info = at(0.0, 0.0)
    assert done and info["coverage"] == pytest.approx(1.0) and info["position_error"] < 1e-6
    assert at(0.0, np.pi)[1]                                   # half a turn matches a box
    assert at(0.01, 0.1)[1] and not at(0.02, 0.0)[1] and not at(0.0, 0.25)[1]
    r_in, _, _ = at(0.0, 0.0)
    r_out, _, _ = at(0.02, 0.0)
    assert r_in - r_out > env.goal_bonus * 0.9                  # the bonus follows the pose rule
    env.close()


def test_scripted_expert_solves_the_box_task(box_task):
    from modo_sim.experts import PushTExpert

    env = gym.make(register_mesh_task(box_task), obs_mode="state")
    obs, _ = env.reset(seed=200000)
    expert = PushTExpert(env.unwrapped.backend)
    expert.reset()
    for _ in range(300):
        obs, _, term, trunc, info = env.step(expert(obs))
        if term or trunc:
            break
    assert info["is_success"] and info["position_error"] <= 0.015
    env.close()


@pytest.mark.parametrize("obs_mode", ["state", "rgb_state"])
def test_nonconvex_mesh_in_millimetres_footprint_collision(tmp_path, obs_mode, monkeypatch):
    monkeypatch.setattr(push_mesh, "_coacd_available", lambda: False)
    path = build_task(_l_obj(tmp_path / "l_block.obj"), tmp_path / "l", scale=0.001, mass=0.3)
    assert load_task(path)[0]["name"] == "LBlock"                       # the default name comes from the file
    path = build_task(_l_obj(tmp_path / "l_block.obj"), tmp_path / "l", name=_name(tmp_path, "L"), scale=0.001, mass=0.3)
    spec, folder = load_task(path)
    assert spec["collision"] == "footprint" and spec["convex_ratio"] < 0.9
    assert spec["footprint"]["area_m2"] == pytest.approx(0.0051) and spec["footprint"]["symmetry_order"] == 1
    assert (folder / "object.stl").exists() and not list(folder.glob("piece_*.stl"))
    env = gym.make(register_mesh_task(path), obs_mode=obs_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(env.unwrapped, skip_render_check=True)
    b = env.unwrapped.backend
    assert b.model.body_mass[b._body_ids["t_block"]] == pytest.approx(0.3, rel=1e-6)
    env.close()


@pytest.mark.skipif(importlib.util.find_spec("coacd") is None, reason="CoACD (optional) not installed")
def test_nonconvex_mesh_convex_pieces(tmp_path):
    path = build_task(_l_obj(tmp_path / "l.obj"), tmp_path / "l", name=_name(tmp_path, "LPieces"), scale=0.001, collision="pieces")
    spec, folder = load_task(path)
    assert spec["collision"] == "pieces" and len(list(folder.glob("piece_*.stl"))) == len(spec["collision_volumes_m3"]) >= 2
    env = gym.make(register_mesh_task(path), obs_mode="state")
    env.reset(seed=1)
    env.step(np.zeros(2, np.float32))
    env.close()


def test_rejects_bad_input(tmp_path, box_task):
    write_stl(tmp_path / "big.stl", *box_mesh((300.0, 50.0, 40.0)))
    with pytest.raises(ValueError, match="scale"):
        build_task(tmp_path / "big.stl", tmp_path / "big")             # millimetres read as metres
    with pytest.raises(ValueError, match="name"):
        build_task(tmp_path / "big.stl", tmp_path / "x", name="9 bad", scale=0.001)
    with pytest.raises(ValueError, match="collision"):
        build_task(tmp_path / "big.stl", tmp_path / "x", scale=0.001, collision="vhacd")
    other = build_task(tmp_path / "big.stl", tmp_path / "other", name=load_task(box_task)[0]["name"], scale=0.0001)
    register_mesh_task(box_task)
    with pytest.raises(ValueError, match="already registered"):
        register_mesh_task(other)
    if importlib.util.find_spec("coacd") is None:
        with pytest.raises(ImportError, match="pip install coacd"):
            build_task(tmp_path / "big.stl", tmp_path / "x", scale=0.0001, collision="pieces")
    with pytest.raises(ValueError, match="xml_path"):
        push_mesh.ModoPushMeshEnv(task=box_task, xml_path="x.xml")


def test_script_example_build_check_and_resume(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("mesh_task_script", ROOT / "benchmarks" / "mesh_task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stl = tmp_path / "box.stl"
    assert mod.main(["example", "--out", str(stl)]) == 0
    assert mod.main(["build", str(stl), "--out", str(tmp_path / "t"), "--name", _name(tmp_path, "ScriptBox"), "--mass", "0.2"]) == 0
    assert f"ModoPushMesh-{_name(tmp_path, 'ScriptBox')}-v0" in capsys.readouterr().out
    # On Linux the expert solves the first episode; on macOS and Windows contacts differ in the last digits
    # (as in test_golden.py), so there it must solve at least one of three episodes (issue #587).
    n = 1 if sys.platform == "linux" else 3
    r = mod.check(tmp_path / "t", episodes=n)
    assert r["n"] == n and (tmp_path / "t" / "check.json").exists()
    assert r["success_rate"] == 1.0 if n == 1 else r["success_rate"] > 0, r["episodes"]
    saved = json.loads((tmp_path / "t" / "check.json").read_text())
    saved["episodes"][0]["steps"] = -1                                  # marks the stored episode
    (tmp_path / "t" / "check.json").write_text(json.dumps(saved))
    assert mod.check(tmp_path / "t", episodes=n)["episodes"][0]["steps"] == -1   # reused, not rerun
