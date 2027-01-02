# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of verdicts to the success threshold (issue #441)."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import threshold_sensitivity as ts  # noqa: E402


def test_sweep_on_a_synthetic_world():
    """The model is exact above 0.9 and fails every episode between 0.85 and 0.9 that physics passes."""
    G = np.array([[0.80, 0.88, 0.95, 0.99], [0.70, 0.86, 0.92, 0.97]])
    W = G.copy()
    W[(G >= 0.85) & (G < 0.9)] = 0.5
    rows = ts.sweep(G, [W], thresholds=(0.85, 0.9), resamples=50)
    lo, hi = rows
    assert hi["point"]["agreement"] == 1.0 and hi["point"]["false_fail_rate"] == 0.0
    assert lo["point"]["false_fail_rate"] == pytest.approx(2 / 6) and lo["point"]["false_pass_rate"] == 0.0
    assert lo["physics_pass_rate"] == pytest.approx(6 / 8) and lo["model_pass_rate"] == pytest.approx(4 / 8)


def test_pass_rates_fall_as_the_threshold_rises_and_bad_input():
    rng = np.random.default_rng(0)
    G = rng.uniform(0, 1, (5, 30))
    rows = ts.sweep(G, [np.clip(G + rng.normal(0, 0.05, G.shape), 0, 1)], resamples=20)
    rates = [r["physics_pass_rate"] for r in rows]
    assert rates == sorted(rates, reverse=True)
    with pytest.raises(ValueError, match="thresholds"):
        ts.sweep(G, [G], thresholds=(1.5,), resamples=5)
    with pytest.raises(ValueError, match="shape"):
        ts.sweep(G, [G[:, :3]], resamples=5)


def test_committed_outputs(tmp_path):
    res = ts.run(resamples=20)
    bench = next(r for r in res["rows"] if r["threshold"] == res["benchmark_threshold"])
    assert 0 <= bench["point"]["agreement"] <= 1 and res["seeds"] == 3
    alt = ts.alt_text(res)
    assert "(benchmark)" in ts.table(res, "x.png") and alt.startswith("Line plot")
    assert not any(char.isdigit() for char in alt)
    assert ts.main(["--check"]) == 0
    pytest.importorskip("matplotlib")                                     # not installed on every CI runner
    ts.plot(res, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_benchmark_threshold_matches_the_baselines_table():
    """At 0.95 the sweep gives the same verdict point values as the baselines table's world-model row."""
    _, G, W, _ = ts.bt.physics_and_model(None)
    row = ts.sweep(G, W, thresholds=(ts.bt.SUCCESS,), resamples=10)[0]
    ref = ts.bt.score_verdicts(G >= ts.bt.SUCCESS, [w >= ts.bt.SUCCESS for w in W], 10, 0)
    assert row["point"] == ref["point"]
