# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Standard pose reader: accurate on rendered Push-T frames, and usable as a world model through FrameModel."""

import math

import mujoco
import numpy as np

from modo_sim.bench import pose_reader as pr


def _render(b, tx, ty, yaw, px, py):
    q, d = b._qpos_idx, b.data
    d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = tx, ty, yaw
    d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = px, py
    mujoco.mj_forward(b.model, d)
    return b.render_rgb()


def test_reader_is_accurate_on_rendered_frames():
    from modo_sim.physics.mujoco_backend import MujocoBackend

    b = MujocoBackend()
    b.reset(seed=0)
    rng = np.random.default_rng(21)
    for _ in range(6):
        tx, ty = rng.uniform(-0.2, 0.2, 2)
        yaw = rng.uniform(-np.pi, np.pi)
        px, py = (0.27, 0.27) if tx < 0 else (-0.27, -0.27)
        p = pr.read_pose(_render(b, tx, ty, yaw, px, py))
        assert math.hypot(p[2] - tx, p[3] - ty) < 0.003
        assert abs((math.degrees(math.atan2(p[5], p[4]) - yaw) + 180) % 360 - 180) < 1.5
        assert math.hypot(p[0] - px, p[1] - py) < 0.003
    b.close()


def test_projection_and_masks():
    pts = pr.project(np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]))
    assert np.allclose(pts[0], [64, 64]) and pts[1, 0] > 64 and pts[2, 1] < 64   # x right, y up
    frame = np.full((128, 128, 3), 255, np.uint8)
    frame[10:20, 10:20] = (61, 155, 255)      # block blue
    frame[40:45, 40:45] = (255, 99, 79)       # pusher red
    frame[60:70, 60:70] = (64, 192, 128)      # green target
    frame[0:3, :] = (51, 59, 71)              # dark rail
    assert pr.blue_mask(frame)[10:20, 10:20].min() == 1.0 and pr.blue_mask(frame).sum() == 100
    assert pr.red_mask(frame)[40:45, 40:45].min() > 0.99 and pr.red_mask(frame)[10:20, 10:20].max() == 0


def test_frame_model_matches_readout_oracle(tmp_path):
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark("oracle-readout", expert_eps=(0.0,), references=False, seeds=1, horizon=12, bootstrap=0,
                        protocol="1.0", gt_cache=tmp_path)
    row = res["policies"][0]
    assert abs(row["gt_final_coverage"] - row["wm_final_coverage"]) < 0.05
