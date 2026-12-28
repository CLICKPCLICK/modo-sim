# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Outcome from the final frame (issue #423), on synthetic frames with known poses."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.bench.metrics import success_coverage
from modo_sim.real import outcome_frame as of


def _frame(x, y, yaw, env_id="ModoPushT-v0"):
    env = gym.make(env_id, obs_mode="rgb_state").unwrapped
    obs, info = env.reset(seed=0, options={"start_pose": {"t_x": x, "t_y": y, "t_yaw": yaw,
                                                         "pusher_x": 0.27, "pusher_y": 0.27}})
    env.close()
    return obs["rgb"], float(info["coverage"])


def test_reads_coverage_and_success_of_known_poses():
    on_goal, cov = _frame(0.002, -0.001, 0.02)
    got = of.outcome(on_goal)
    assert got["found"] and abs(got["coverage"] - cov) < 0.03 and got["success"] == (cov >= 0.95)
    off, cov_off = _frame(0.12, 0.08, 1.5)
    got = of.outcome(off)
    assert got["success"] is False and abs(got["coverage"] - cov_off) < 0.03
    assert abs(got["t_x"] - 0.12) < 0.003 and abs(got["t_y"] - 0.08) < 0.003


def test_task_rule_and_missing_block():
    frame, _ = _frame(0.0, 0.0, 0.0, "ModoPushL-v0")
    got = of.outcome(frame, "ModoPushL-v0")
    assert got["found"] and got["success"] == (got["coverage"] >= success_coverage("ModoPushL-v0"))
    nothing = of.outcome(np.full((128, 128, 3), 128, np.uint8))
    assert nothing["found"] is False and nothing["coverage"] is None


def test_error_report_and_command_line(tmp_path, capsys):
    rep = of.error_report(n=6, seed=2)
    assert rep["frames"] == rep["found"] == 6 and rep["coverage_abs_error"]["max"] < 0.05
    assert sum(r["near_goal"] for r in rep["per_frame"]) == 3
    from PIL import Image

    frame, _ = _frame(0.01, 0.0, 0.1)
    Image.fromarray(frame).save(tmp_path / "f.png")
    assert of.main([str(tmp_path / "f.png")]) == 0
    assert '"found": true' in capsys.readouterr().out
    assert of.main(["--report", "2", "--out", str(tmp_path / "r.json")]) == 0 and (tmp_path / "r.json").exists()
    with pytest.raises(SystemExit):
        of.main([])
