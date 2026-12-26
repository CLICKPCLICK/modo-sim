# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Isotonic coverage calibration (issue #140)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import coverage_calibration as cc  # noqa: E402


def test_pav_is_monotone_and_matches_known_fits():
    xs, p = cc.pav([1, 2, 3, 4], [1, 0, 1, 1])
    np.testing.assert_allclose(p, [0.5, 0.5, 1, 1])
    xs, p = cc.pav([3, 1, 2, 2], [0, 0, 1, 0])        # unsorted with a tie at x=2
    np.testing.assert_allclose(xs, [1, 2, 3])
    np.testing.assert_allclose(p, [0, 1 / 3, 1 / 3])
    rng = np.random.default_rng(200000)
    xs, p = cc.pav(rng.uniform(size=500), rng.integers(0, 2, 500))
    assert np.all(np.diff(p) >= -1e-12)


def test_apply_map_is_a_step_function():
    xs, p = np.array([0.2, 0.5, 0.9]), np.array([0.1, 0.4, 0.8])
    np.testing.assert_allclose(cc.apply_map(xs, p, [0.0, 0.2, 0.6, 0.95]), [0.1, 0.1, 0.4, 0.8])


def test_known_calibration_is_recovered():
    # P(pass | x) = x exactly: after fitting, ECE on fresh data is small and the map follows the diagonal.
    rng = np.random.default_rng(200001)
    x = rng.uniform(size=20000)
    y = (rng.uniform(size=x.size) < x).astype(float)
    xs, p = cc.pav(x, y)
    x2 = rng.uniform(size=20000)
    y2 = (rng.uniform(size=x2.size) < x2).astype(float)
    q = cc.apply_map(xs, p, x2)
    assert cc.ece(q, y2) < 0.03
    assert np.abs(cc.apply_map(xs, p, [0.25, 0.5, 0.75]) - [0.25, 0.5, 0.75]).max() < 0.06
    assert cc.brier(q, y2) < cc.brier((x2 >= 0.95).astype(float), y2)


def test_brier_ece_and_reliability_basics():
    assert cc.brier([1, 0], [1, 0]) == 0.0
    assert cc.ece([1.0, 0.0], [1, 0]) == 0.0
    assert cc.ece([0.9, 0.9], [0, 0]) == pytest.approx(0.9)
    rel = cc.reliability([0.05, 0.95, 0.95], [0, 1, 0], bins=10)
    assert rel[0]["n"] == 1 and rel[9]["n"] == 2 and rel[9]["pass_rate"] == 0.5 and rel[5]["n"] == 0


def _file(tmp_path, name, gt, wm, names=("a", "b")):
    rows = [{"policy": n, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)}
            for n, g, w in zip(names, gt, wm)]
    f = tmp_path / name
    f.write_text(json.dumps({"summary": {}, "policies": rows}))
    return str(f)


def test_end_to_end_fits_on_dev_only(tmp_path):
    rng = np.random.default_rng(200002)

    def make(n):
        wm = rng.uniform(0.6, 1.0, size=(2, n))
        gt = np.where(rng.uniform(size=wm.shape) < (wm - 0.6) / 0.4, 0.97, 0.5)   # biased low: passes below 0.95
        return gt, wm
    dev, test = _file(tmp_path, "d.json", *make(400)), _file(tmp_path, "t.json", *make(400))
    out = tmp_path / "o.json"
    assert cc.main(["--dev", dev, "--test", test, "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["test"]["calibrated"]["brier"] < r["test"]["raw"]["brier"]
    assert r["test"]["calibrated"]["ece"] < r["test"]["raw"]["ece"]
    assert 0.5 < r["test"]["calibrated"]["auroc"] <= 1.0
    # the map depends only on the dev file
    other = _file(tmp_path, "t2.json", *make(400))
    assert cc.calibrate(dev, other)["map"] == r["map"]
    with pytest.raises(ValueError):
        cc.calibrate(dev, _file(tmp_path, "x.json", *make(10), names=("a", "z")))
