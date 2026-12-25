# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/real2sim/replay_episodes.py on a small synthetic fixture in the LeRobot and track_t formats."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replay_episodes", ROOT / "scripts" / "real2sim" / "replay_episodes.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

F = 21


def _fixture(tmp_path):
    rows, poses = [], []
    for e in range(4):
        if e == 1:      # pushes the T's top bar to the right by 10 cm
            pusher = np.stack([np.linspace(-0.25, -0.05, F), np.full(F, 0.044)], 1)
            t = np.array([[0.0, 0.0, 0.0, 1.0]] * F)
            t[-1] = [0.08, 0.0, 0.0, 1.0]
        else:           # pusher stays away: the T does not move
            pusher = np.tile([[-0.25, -0.25]], (F, 1))
            t = np.array([[0.0, 0.0, 0.0, 1.0]] * F)
        if e == 3:      # never tracked confidently: skipped
            t[:, 3] = 0.5
        for f in range(F):
            rows.append({"episode_index": e, "frame_index": f, "observation.state": [*pusher[f], 0.0]})
            poses.append({"episode_index": e, "frame_index": f, "x": t[f, 0], "y": t[f, 1], "yaw": t[f, 2],
                          "score": t[f, 3]})
    data, csv = tmp_path / "data.parquet", tmp_path / "poses.csv"
    pd.DataFrame(rows).to_parquet(data)
    pd.DataFrame(poses).to_csv(csv, index=False)
    return data, csv


def test_replay_episodes_writes_documented_rows(tmp_path):
    data, csv = _fixture(tmp_path)
    out = tmp_path / "o.jsonl"
    assert rp.main(["--data", str(data), "--poses", str(csv), "--scale", "1.0", "--center", "0", "0",
                    "--goal", "0", "0", "0", "--out", str(out)]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    rows, summary = lines[:-1], lines[-1]["summary"]
    assert [r["episode"] for r in rows] == [0, 1, 2] and summary["skipped"] == [3] and summary["episodes"] == 3
    keys = {"episode", "start_frame", "end_frame", "frames", "real_start_coverage", "real_final_coverage",
            "sim_final_coverage", "final_position_error_cm", "final_yaw_error_deg", "real_success", "sim_success"}
    assert all(set(r) == keys for r in rows)
    still = rows[0]
    assert still["real_final_coverage"] == pytest.approx(1.0, abs=0.01)
    assert still["sim_final_coverage"] == pytest.approx(1.0, abs=0.02) and still["final_position_error_cm"] < 0.5
    pushed = rows[1]
    assert pushed["real_final_coverage"] < 0.8 and pushed["sim_final_coverage"] < 0.95   # the replay moved the T too
    assert summary["goal_real_frame"] == [0.0, 0.0, 0.0] and summary["success_agreement"] is not None


def test_replay_moves_the_block_with_the_pusher():
    r = rp.Replayer(1.0, (0.0, 0.0))
    pusher = np.stack([np.linspace(-0.25, -0.05, F), np.full(F, 0.044)], 1)
    end = r.run(np.zeros(3), pusher)
    assert end[0] > 0.03 and abs(end[1]) < 0.05
    still = r.run(np.zeros(3), np.tile([[-0.25, -0.25]], (F, 1)))
    assert np.allclose(still, 0.0, atol=1e-3)


def test_goal_defaults_to_the_median_final_pose_and_npy_poses(tmp_path):
    data, _ = _fixture(tmp_path)
    pusher = rp.load_pusher(data)
    t = np.zeros((4 * F, 5))
    t[:, 3] = 1.0
    t[F:2 * F, 0] = 0.01      # episode 1 sits 1 cm to the right
    np.save(tmp_path / "t_track.npy", t)
    poses = rp.load_poses(tmp_path / "t_track.npy", pusher)
    rows = rp.episode_outcomes(pusher, poses, scale=1.0, center=(0.0, 0.0))
    assert rows[-1]["summary"]["goal_real_frame"][:2] == [0.0, 0.0] and rows[-1]["summary"]["episodes"] == 4


def test_table_scene_has_no_rails_or_limits():
    x = rp.table_scene_xml()
    assert "<geom name=\"rail_" not in x and 'range="-0.315 0.315"' not in x and 'ctrlrange="-0.315 0.315"' not in x
