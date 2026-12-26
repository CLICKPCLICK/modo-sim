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
    ks = np.array([5, 10, 20])
    refs = {f"{r}_H{H}": np.abs(np.random.default_rng(0).normal(0, 0.01, (len(ks), 2))) for r in ("still", "default", "fitted")}
    track = tmp_path / "track.npz"
    np.savez(track, T=T, S=S, scale=np.float64(1000.0), **{f"k_H{H}": ks}, **refs)
    (tmp_path / "tiny_still_model.py").write_text(TINY_MODEL)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "real_track.json"
    _run(monkeypatch, "real_pusht_track.py", "--world-model", "tiny_still_model:StillT", "--track", str(track),
         "--horizons", str(H), "--max-windows", "2", "--out", str(out))
    d = json.loads(out.read_text())
    assert d["world_model"] == "still_t" and d["1s"]["world_model"]["n"] == 2
    assert set(d["1s"]) == {"world_model", "ref_still", "ref_default", "ref_fitted"}
