# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Episode-bootstrap intervals of fitted physics parameters (issue #420), on synthetic data with known parameters."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("physics_intervals", ROOT / "benchmarks" / "physics_intervals.py")
pi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)

TRUE = {"fl_xy": 2.0, "fl_yaw": 0.5}


def _synthetic(episodes=40, per=12, noise=0.3, seed=0):
    """Segments of a pushed block: displacement = force / fl_xy, turn = torque / fl_yaw, plus noise per episode."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(episodes), per)
    force = rng.uniform(1, 3, len(groups))
    torque = rng.uniform(0.2, 0.6, len(groups))
    ep_bias = rng.normal(0, noise, episodes)[groups]
    disp = force / TRUE["fl_xy"] * (1 + 0.1 * ep_bias) + rng.normal(0, 0.02, len(groups))
    turn = torque / TRUE["fl_yaw"] * (1 + 0.1 * ep_bias) + rng.normal(0, 0.02, len(groups))
    calls = []

    def fit(idx):
        calls.append(len(idx))
        return {"fl_xy": float(force[idx] @ force[idx] / (force[idx] @ disp[idx])),
                "fl_yaw": float(torque[idx] @ torque[idx] / (torque[idx] @ turn[idx]))}
    return groups, fit, calls


def test_resample_keeps_whole_episodes():
    groups = np.repeat([7, 8, 9], [2, 3, 4])
    idx = pi.resample(groups, np.random.default_rng(1))
    picked = groups[idx]
    for g in np.unique(picked):                          # a drawn episode brings all its segments, as often as drawn
        assert (picked == g).sum() % (groups == g).sum() == 0
    assert len(np.unique(picked)) <= 3


def test_intervals_cover_the_known_parameters():
    groups, fit, _ = _synthetic()
    state = pi.bootstrap(groups, fit, 200, seed=0, log=lambda *_: None)
    iv = pi.intervals(state["point"], state["replicates"], 0.95)
    for name, value in TRUE.items():
        assert iv[name]["point"] == pytest.approx(value, rel=0.05)
        assert iv[name]["low"] < iv[name]["point"] < iv[name]["high"]
    assert "fl_yaw/fl_xy" in iv
    # over many synthetic data sets, the 95% interval holds the true value in most of them
    hits = []
    for k in range(30):
        g, f, _ = _synthetic(seed=100 + k)
        st = pi.bootstrap(g, f, 100, seed=k, log=lambda *_: None)
        hits.append(all(r["low"] <= TRUE[n] <= r["high"] for n, r in pi.intervals(st["point"], st["replicates"]).items()
                        if n in TRUE))
    assert np.mean(hits) >= 0.8
    # more noise between episodes gives wider intervals
    g2, fit2, _ = _synthetic(noise=1.5)
    s2 = pi.bootstrap(g2, fit2, 200, seed=0, log=lambda *_: None)
    assert pi.intervals(s2["point"], s2["replicates"])["fl_xy"]["relative_width"] > iv["fl_xy"]["relative_width"]


def test_resume_gives_the_uninterrupted_result(tmp_path):
    groups, fit, calls = _synthetic()
    full = pi.bootstrap(groups, fit, 10, seed=3, log=lambda *_: None)
    partial = tmp_path / "p.json"
    pi.bootstrap(groups, fit, 4, seed=3, partial=partial, log=lambda *_: None)      # an "interrupted" run of 4
    state = json.loads(partial.read_text())
    state["identity"]["n_boot"] = 10                                                 # as if it had stopped at 4 of 10
    partial.write_text(json.dumps(state))
    calls.clear()
    resumed = pi.bootstrap(groups, fit, 10, seed=3, partial=partial, log=lambda *_: None)
    assert len(calls) == 6 and resumed["replicates"] == full["replicates"]


def test_report_and_plot(tmp_path):
    pytest.importorskip("matplotlib")                                     # not installed on every CI runner
    groups, fit, _ = _synthetic()
    state = pi.bootstrap(groups, fit, 20, seed=0, log=lambda *_: None)
    result = {"level": 0.9, "intervals": pi.intervals(state["point"], state["replicates"], 0.9)}
    t = pi.table(result)
    assert t.splitlines()[0].startswith("| parameter |") and "| fl_xy |" in t and "90% interval" in t
    out = tmp_path / "iv.png"
    pi.plot(result, out)
    assert out.stat().st_size > 1000
    (tmp_path / "r.json").write_text(json.dumps(result))
    assert pi.main(["report", str(tmp_path / "r.json")]) == 0
