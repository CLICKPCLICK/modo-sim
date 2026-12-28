# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for benchmark scripts that no other test runs (issue #363).

Each script is run as from the command line (``runpy`` with a patched ``sys.argv``) on tiny inputs: synthetic
files or committed result files, writing only to a temporary folder. They check that the script still runs
end to end and writes the output it documents, not its numbers.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
R = ROOT / "research" / "results" / "push_t"
RUN79A = R / "fidelity_oracle_true_velocity_mixed_80seeds_v02_kaggle_run79a.json"
RUN79B = R / "fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json"


def _run(monkeypatch, script: str, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [str(B / script), *args])
    try:
        runpy.run_path(str(B / script), run_name="__main__")
    except SystemExit as e:          # scripts that end with sys.exit(main())
        assert e.code in (0, None)


def test_verdict_report(monkeypatch, tmp_path, capsys):
    out = tmp_path / "verdicts.json"
    _run(monkeypatch, "verdict_report.py", str(RUN79A), str(RUN79B), "--out", str(out))
    rows = json.loads(out.read_text())
    assert len(rows) == 2 and all("kappa" in r["verdicts"] for r in rows)
    assert "kappa" in capsys.readouterr().out


def test_velocity_channel_comparison(monkeypatch, tmp_path):
    out = tmp_path / "channels.json"
    _run(monkeypatch, "velocity_channel_comparison.py", "--out", str(out))
    d = json.loads(out.read_text())
    assert len(d["pairs"]) == 4
    for p in d["pairs"].values():
        lo, hi = p["kappa_change_ci95"]
        assert lo <= hi and p["n_start_states"] == 80


def test_plot_fidelity_scatter(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "scatter.png"
    _run(monkeypatch, "plot_fidelity_scatter.py", str(RUN79A), str(RUN79B), "--titles", "true velocity",
         "finite differences", "--out", str(out))
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_failure_boundary_tiny_scan(monkeypatch, tmp_path):
    out = tmp_path / "boundary.json"
    _run(monkeypatch, "failure_boundary.py", "--world-model", "oracle", "--factor", "mass", "--values", "1.0", "3.0",
         "--expert-eps", "0", "--seeds", "1", "--horizon", "30", "--out", str(out))
    d = json.loads(out.read_text())
    assert [q["k"] for q in sorted(d["points"], key=lambda q: q["k"])] == [1.0, 3.0]
    per = d["boundary"]["mass"]["per_policy"]["expert_eps0"]
    assert per["values"] == [1.0, 3.0] and len(per["gt_success"]) == len(per["wm_success"]) == 2
    assert out.with_suffix(".partial.json").exists()     # saved after every scan value, for resuming


TINY_MODEL = '''
import numpy as np


class StillT:
    """Non-privileged toy world model: the block stays where the context put it."""
    name, context = "still_t", 2

    def reset(self, frames, actions, states=None):
        assert frames.shape == (2, 128, 128, 3) and actions.shape == (1, 2)
        return np.tile(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], np.float32), (2, 1))

    def step(self, action):
        return np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], np.float32)
'''


def test_real_pusht_track_on_a_synthetic_track(monkeypatch, tmp_path):
    n, H = 40, 10
    t = np.linspace(0, 1, n)
    T = np.stack([200 + 20 * t, 250 + 10 * t, 0.3 * t], 1)            # tracked T (pixels, pixels, rad)
    S = np.stack([150 + 40 * t, 240 + 15 * t], 1)                     # pusher (pixels)
    ks = np.array([5, 8, 22])
    ep = np.repeat([3, 7], n // 2)                                     # two episodes of 20 frames
    refs = {f"{r}_H{H}": np.abs(np.random.default_rng(0).normal(0, 0.01, (len(ks), 2))) for r in ("still", "default", "fitted")}
    track = tmp_path / "track.npz"
    np.savez(track, T=T, S=S, ep=ep, scale=np.float64(1000.0), **{f"k_H{H}": ks}, **refs)
    from modo_sim.real.pusht_track import episodes_sha256, validate
    held = tmp_path / "heldout.json"
    held.write_text(json.dumps({"dataset": "fixture", "episodes": [3, 7], "sha256": episodes_sha256([3, 7])}))
    (tmp_path / "tiny_still_model.py").write_text(TINY_MODEL)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "real_track.json"
    _run(monkeypatch, "real_pusht_track.py", "--world-model", "tiny_still_model:StillT", "--track", str(track),
         "--horizons", str(H), "--max-windows", "2", "--heldout", str(held), "--n-boot", "50", "--out", str(out))
    d = json.loads(out.read_text())
    assert d["world_model"] == "still_t" and d["1s"]["world_model"]["n"] == 2
    assert set(d["1s"]) == {"world_model", "ref_still", "ref_default", "ref_fitted"}
    # issue #407: summary with intervals, one row per window, a leaderboard row
    assert validate(d) == []
    h = d["summary"]["horizons"]["1s"]
    assert h["windows"] == 2 and h["episodes"] == 1 and d["summary"]["heldout_sha256"] == episodes_sha256([3, 7])
    lo, hi = h["world_model"]["ci95"]["pos_cm_median"]
    assert lo - 0.01 <= h["world_model"]["pos_cm_median"] <= hi + 0.01
    assert [(r["k"], r["episode"]) for r in d["windows"]] == [(5, 3), (8, 3)]
    assert d["leaderboard"]["world_model_1s_pos_cm"] == h["world_model"]["pos_cm_median"]
    assert {"still_1s_pos_cm", "default_1s_pos_cm", "fitted_1s_pos_cm"} <= set(d["leaderboard"])


def test_real_pusht_track_refuses_windows_outside_the_heldout_list(monkeypatch, tmp_path):
    n, H = 40, 10
    t = np.linspace(0, 1, n)
    T = np.stack([200 + 20 * t, 250 + 10 * t, 0.3 * t], 1)
    S = np.stack([150 + 40 * t, 240 + 15 * t], 1)
    refs = {f"{r}_H{H}": np.zeros((1, 2)) for r in ("still", "default", "fitted")}
    track = tmp_path / "track.npz"
    np.savez(track, T=T, S=S, ep=np.repeat([3, 7], n // 2), scale=np.float64(1000.0), **{f"k_H{H}": np.array([25])},
             **refs)
    from modo_sim.real.pusht_track import episodes_sha256
    held = tmp_path / "heldout.json"
    held.write_text(json.dumps({"episodes": [3], "sha256": episodes_sha256([3])}))
    (tmp_path / "tiny_still_model.py").write_text(TINY_MODEL)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="not in the held-out list"):
        _run(monkeypatch, "real_pusht_track.py", "--world-model", "tiny_still_model:StillT", "--track", str(track),
             "--horizons", str(H), "--heldout", str(held), "--out", str(tmp_path / "o.json"))


def test_real_pusht_track_quality_report_and_exclude(monkeypatch, tmp_path):
    """Issue #490: a tracker jump in one episode is recorded, and with --quality exclude its windows are left out."""
    n, H = 40, 10
    t = np.linspace(0, 1, n)
    T = np.stack([0.2 + 0.02 * t, 0.25 + 0.01 * t, 0.3 * t, np.full(n, 0.99), np.full(n, 800.0)], 1)
    T[24, 0] += 0.3                                                     # 30 cm in one frame of episode 7
    S = np.stack([0.15 + 0.04 * t, 0.24 + 0.015 * t], 1)
    ks = np.array([5, 8, 22])
    ep = np.repeat([3, 7], n // 2)
    refs = {f"{r}_H{H}": np.abs(np.random.default_rng(0).normal(0, 0.01, (len(ks), 2))) for r in ("still", "default", "fitted")}
    track = tmp_path / "track.npz"
    np.savez(track, T=T, S=S, ep=ep, vis_frac=np.full(n, 0.9), scale=np.float64(1.0), **{f"k_H{H}": ks}, **refs)
    from modo_sim.real.pusht_track import episodes_sha256, validate
    held = tmp_path / "heldout.json"
    held.write_text(json.dumps({"dataset": "fixture", "episodes": [3, 7], "sha256": episodes_sha256([3, 7])}))
    (tmp_path / "tiny_still_model.py").write_text(TINY_MODEL)
    monkeypatch.chdir(tmp_path)
    for mode, windows in (("report", 3), ("exclude", 2)):
        out = tmp_path / f"{mode}.json"
        _run(monkeypatch, "real_pusht_track.py", "--world-model", "tiny_still_model:StillT", "--track", str(track),
             "--horizons", str(H), "--heldout", str(held), "--n-boot", "20", "--quality", mode, "--out", str(out))
        d = json.loads(out.read_text())
        assert validate(d) == []
        q = d["summary"]["quality"]
        assert q["mode"] == mode and q["flagged"] == 1 and q["episodes_per_check"] == {"pose_jump": 1}
        assert list(q["flagged_episodes"]) == ["columbia_pusht/0007"]
        assert q["excluded_dataset_episodes"] == ([7] if mode == "exclude" else [])
        assert d["summary"]["horizons"]["1s"]["windows"] == windows
