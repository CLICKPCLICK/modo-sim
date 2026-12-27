# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Time to divergence (benchmarks/divergence.py, issue #242)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import divergence as dv  # noqa: E402


def test_step_errors_and_time_to_divergence():
    states = np.zeros((5, 11))
    states[:, 6] = 1.0
    poses = np.zeros((5, 6))
    poses[:, 4] = 1.0
    poses[:, 2] = [0, 0.005, 0.01, 0.03, 0.05]           # block drifts in x: 0, 0.5, 1, 3, 5 cm
    poses[4, 4:6] = [0.0, 1.0]                            # and turns 90 degrees at the end
    e = dv.step_errors(poses, states)
    np.testing.assert_allclose(e["block_cm"], [0, 0.5, 1, 3, 5], atol=1e-9)
    assert e["yaw_deg"][4] == pytest.approx(90) and e["pusher_cm"].max() == 0
    assert dv.time_to_divergence(e["block_cm"], 1) == 2   # first step after the hand-over above 2 cm
    assert dv.time_to_divergence(e["block_cm"], 1, threshold=10) is None


def test_summary_median_and_families():
    eps = [{"time_to_divergence": t, "block_cm": [0.0, 1.0]} for t in (5, 9, None)]
    s = dv.summarise(eps, 149)
    assert s["share_diverged"] == pytest.approx(2 / 3) and s["median_time_to_divergence"] == 9
    assert dv.summarise(eps[1:] + [eps[2]], 149)["median_time_to_divergence"] is None   # under half diverged
    assert dv.family("dp_pusht_state_step10000") == "dp" and dv.family("expert_eps0.5") == "expert"
    assert dv.family("random") == "random"


def test_true_velocity_oracle_never_diverges(tmp_path):
    out = tmp_path / "d.json"
    assert dv.main(["--world-model", "oracle-true-velocity", "--expert-eps", "0", "0.5", "--seeds", "2",
                    "--horizon", "40", "--save-steps", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    for name, p in res["policies"].items():
        assert all(e["time_to_divergence"] is None for e in p["episodes"]), name
        assert all(e["final_block_cm"] < 0.1 for e in p["episodes"])
    assert res["families"]["expert"]["share_diverged"] == 0.0 and res["protocol"] == "1.0"
    steps = np.load(out.with_suffix(".npz"))
    assert set(steps.files) >= {"expert_eps0__s200000__block_cm", "expert_eps0.5__s200001__yaw_deg"}


def test_no_per_step_file_without_the_flag_and_plot(tmp_path):
    out = tmp_path / "d.json"
    dv.main(["--world-model", "oracle-true-velocity", "--expert-eps", "0", "--seeds", "1", "--horizon", "10",
             "--out", str(out)])
    assert not out.with_suffix(".npz").exists()
    pytest.importorskip("matplotlib")
    from benchmarks import plot_divergence

    png = plot_divergence.plot(json.loads(out.read_text()), tmp_path / "d.png")
    assert png.read_bytes()[:4] == b"\x89PNG"
