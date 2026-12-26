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


def _report_module():
    s = importlib.util.spec_from_file_location("replay_report", ROOT / "scripts" / "real2sim" / "replay_report.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_replay_report_on_the_fixture(tmp_path, capsys):
    """scripts/real2sim/replay_report.py summarises the JSONL of replay_episodes.py (issue #125)."""
    pytest.importorskip("matplotlib")
    rr = _report_module()
    data, csv = _fixture(tmp_path)
    jl = tmp_path / "o.jsonl"
    rp.main(["--data", str(data), "--poses", str(csv), "--scale", "1.0", "--center", "0", "0",
             "--goal", "0", "0", "0", "--out", str(jl)])
    out, plot = tmp_path / "rep.json", tmp_path / "plots" / "scatter.png"
    assert rr.main([str(jl), "--out", str(out), "--plot", str(plot), "--bootstrap", "200"]) == 0
    rep = json.loads(out.read_text())
    rows = rr.load_rows(jl)
    assert rep["episodes"] == len(rows) == 3
    assert rep["success_agreement"]["value"] == pytest.approx(
        np.mean([r["real_success"] == r["sim_success"] for r in rows]))
    assert set(rep["final_position_error_cm"]) == {"q10", "q25", "q50", "q75", "q90"}
    assert rep["final_position_error_cm"]["q50"] == pytest.approx(
        np.median([r["final_position_error_cm"] for r in rows]))
    ci = rep["spearman_final_coverage"]["ci95"]
    assert ci["n_kept"] <= 200 and (ci["low"] is None or ci["low"] <= ci["high"])
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"           # written without a display
    assert "Spearman of final coverage" in capsys.readouterr().out


def test_replay_report_metrics_on_known_rows():
    rr = _report_module()
    rows = [{"real_final_coverage": c, "sim_final_coverage": c + 0.01, "real_success": c > 0.9,
             "sim_success": c > 0.9, "final_position_error_cm": e, "final_yaw_error_deg": 2 * e}
            for c, e in [(0.2, 1.0), (0.5, 2.0), (0.8, 3.0), (0.95, 4.0), (0.97, 5.0)]]
    rep = rr.report(rows, n_boot=100)
    assert rep["spearman_final_coverage"]["value"] == pytest.approx(1.0)
    assert rep["success_agreement"]["value"] == 1.0 and rep["success_kappa"]["value"] == pytest.approx(1.0)
    assert rep["final_yaw_error_deg"]["q50"] == pytest.approx(6.0)
    rows[0]["sim_success"] = True
    assert rr.report(rows, n_boot=10)["success_counts"]["false_pass"] == 1
