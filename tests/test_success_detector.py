# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Learned success detector analysis (issue #438)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import success_detector as sd  # noqa: E402


def test_detector_learns_the_rule_on_a_small_sample():
    off, cov = sd.sample_poses(1500, seed=7)
    y = cov >= sd.THRESHOLD
    w = sd.fit_logistic(sd.features(off), y.astype(float))
    pred = sd.predict(w, sd.features(off))
    assert np.mean(pred == y) > 0.9
    assert np.array_equal(w, sd.fit_logistic(sd.features(off), y.astype(float)))   # deterministic


def test_band_errors_count_disagreements():
    cov = np.array([0.5, 0.94, 0.96, 0.99])
    pred = np.array([False, True, False, True])
    bands = {tuple(b["band"]): b["flip_rate"] for b in sd.band_errors(cov, pred)}
    assert bands[(0.93, 0.95)] == 1.0 and bands[(0.95, 0.97)] == 1.0 and bands[(0.0, 0.85)] == 0.0


def test_a_perfect_detector_leaves_verdicts_unchanged():
    rows = [{"gt_final_coverage_per_seed": [0.96, 0.5, 0.97], "wm_final_coverage_per_seed": [0.96, 0.96, 0.2]}]
    bands = [{"band": [lo, min(hi, 1.0)], "n": 1, "flip_rate": 0.0} for lo, hi in zip(sd.BANDS[:-1], sd.BANDS[1:])]
    e = sd.verdict_effect(rows, bands, reps=5)
    assert e["detector_mean"]["kappa"] == e["rule"]["kappa"]
    assert e["detector_mean"]["agreement"] == e["rule"]["agreement"]


def test_committed_outputs_are_current():
    assert sd.main(["--check"]) == 0
