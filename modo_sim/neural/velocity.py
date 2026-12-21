# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Velocity estimates for policies that run inside a world model.

A world model returns poses, but state-based policies (behaviour cloning, Diffusion Policy) also read
velocities. A one-step finite difference gives the average velocity over the last 20 ms step, while the
simulator reports the instantaneous velocity at its end; for the position-controlled pusher the two differ by
about 40% of the velocity's spread. ``LinearVelocityEstimator`` maps the last three finite differences and the
last two executed delta actions linearly to the instantaneous velocity. Its weights are fitted on MuJoCo
rollouts by ``training/fit_velocity_estimator.py`` and stored in ``velocity_estimator.json``.
"""
import json
from pathlib import Path

import numpy as np

from .world_model import pose_to_state

DEFAULT_WEIGHTS = Path(__file__).with_name("velocity_estimator.json")
VEL_IDX = [2, 3, 8, 9, 10]   # pusher vx, vy; T vx, vy, w in the 11-D state


def features(diff_states: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """``diff_states``: the last three finite-difference states (oldest first, (3, 11));
    ``deltas``: the last two executed delta actions (oldest first, (2, 2))."""
    dv = [diff_states[-1 - j][VEL_IDX] for j in range(3)]
    return np.concatenate(dv + [deltas[-1], deltas[-2], [1.0]]).astype(np.float64)


class LinearVelocityEstimator:
    def __init__(self, weights: np.ndarray, dt: float) -> None:
        self.W = np.asarray(weights, np.float64)        # (18, 5)
        self.dt = float(dt)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WEIGHTS) -> "LinearVelocityEstimator":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["weights"]), d["dt"])

    def state(self, poses: np.ndarray, deltas: np.ndarray) -> np.ndarray:
        """11-D state for the newest pose. ``poses``: pose history (T, 6), newest last; ``deltas``: executed delta
        actions, ``deltas[i]`` moved pose ``i`` to pose ``i + 1``. Falls back to the finite difference while the
        history is shorter than four poses."""
        poses = np.asarray(poses[-4:], np.float32)
        est = pose_to_state(poses, self.dt)
        s = est[-1].astype(np.float64)
        if len(poses) < 4 or len(deltas) < 2:
            return s.astype(np.float32)
        s[VEL_IDX] = features(est[-3:], np.asarray(deltas[-2:], np.float64)) @ self.W
        return s.astype(np.float32)
