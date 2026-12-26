# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Savitzky-Golay and Kalman velocity estimators (issue #116)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from modo_sim.neural.velocity import (
    VEL_IDX, KalmanVelocityEstimator, SavitzkyGolayVelocityEstimator, savgol_slope_weights,
)

DT = 0.02


def _poses(T, v=(0.3, -0.2, 0.1, 0.05), w=0.8, accel=0.0):
    t = np.arange(T) * DT
    P = np.zeros((T, 6))
    for i, vi in enumerate(v):
        P[:, i] = 0.01 * i + vi * t + 0.5 * accel * t ** 2
    yaw = 3.0 + w * t                    # crosses +-pi: the estimators must unwrap it
    P[:, 4], P[:, 5] = np.cos(yaw), np.sin(yaw)
    return P, t


def test_savgol_weights_are_exact_on_polynomials():
    t = (np.arange(7) - 6) * DT
    for order in (1, 2, 3):
        w = savgol_slope_weights(7, order, DT)
        assert w @ (2.0 + 3.0 * t + (t ** 2 if order >= 2 else 0)) == pytest.approx(3.0, abs=1e-9)
    with pytest.raises(ValueError):
        savgol_slope_weights(3, 3, DT)


@pytest.mark.parametrize("est", [SavitzkyGolayVelocityEstimator(DT), SavitzkyGolayVelocityEstimator(DT, 7, 3),
                                 KalmanVelocityEstimator(DT)])
def test_constant_velocity_is_recovered(est):
    P, _ = _poses(80)
    s = est.state(P, None)
    assert s.shape == (11,)
    np.testing.assert_allclose(s[VEL_IDX], [0.3, -0.2, 0.1, 0.05, 0.8], atol=2e-3)
    np.testing.assert_allclose(s[[0, 1, 4, 5]], P[-1, :4], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(s[6:8]), 1.0, atol=1e-6)


def test_savgol_degree_two_is_exact_under_constant_acceleration():
    P, t = _poses(10, v=(0.3, 0.0, 0.0, 0.0), w=0.0, accel=2.0)
    v = SavitzkyGolayVelocityEstimator(DT, 5, 2).state(P)[VEL_IDX]
    assert v[0] == pytest.approx(0.3 + 2.0 * t[-1], abs=1e-6)


def test_short_history_falls_back_to_finite_difference():
    P, _ = _poses(2)
    for est in (SavitzkyGolayVelocityEstimator(DT, 5, 2), KalmanVelocityEstimator(DT)):
        s = est.state(P[:1])
        assert np.all(s[VEL_IDX] == 0)
    s = SavitzkyGolayVelocityEstimator(DT, 5, 2).state(P)
    np.testing.assert_allclose(s[VEL_IDX][:4], [0.3, -0.2, 0.1, 0.05], atol=1e-4)


def test_kalman_velocities_shape_and_noise_smoothing():
    rng = np.random.default_rng(200000)
    P, _ = _poses(200)
    noisy = P.copy()
    noisy[:, :4] += rng.normal(0, 2e-4, (200, 4))
    kf = KalmanVelocityEstimator(DT, accel_std=0.5, pos_std=2e-4).velocities(noisy)
    assert kf.shape == (200, 5)
    fd = np.diff(noisy[:, 0]) / DT
    assert np.abs(kf[100:, 0] - 0.3).mean() < 0.5 * np.abs(fd[99:] - 0.3).mean()


def test_eval_script_runs_on_two_start_states(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "benchmarks"))
    try:
        import velocity_estimator_eval as ve
    finally:
        sys.path.remove(str(root / "benchmarks"))
    out = tmp_path / "v.json"
    assert ve.main(["--seeds", "2", "--horizon", "15", "--out", str(out)]) == 0
    import json
    res = json.loads(out.read_text())["rmse"]
    assert set(res) == {"diff", "learned", "sg", "kalman"}
    for r in res.values():
        assert r["steps"] == 4 * 2 * 15
        assert all(np.isfinite(v) for v in r["all"].values())
