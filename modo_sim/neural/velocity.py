# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Velocity estimates for policies that run inside a world model.

A world model returns poses, but state-based policies (behaviour cloning, Diffusion Policy) also read
velocities. A one-step finite difference gives the average velocity over the last 20 ms step, while the
simulator reports the instantaneous velocity at its end; for the position-controlled pusher the two differ by
about 40% of the velocity's spread. ``LinearVelocityEstimator`` maps the last three finite differences and the
last two executed delta actions linearly to the instantaneous velocity. Its weights are fitted on MuJoCo
rollouts by ``training/fit_velocity_estimator.py`` and stored in ``velocity_estimator.json``.

Two model-free alternatives with the same ``state(poses, deltas)`` interface:

* ``SavitzkyGolayVelocityEstimator``: fits a polynomial of degree ``order`` to the last ``window`` poses (least
  squares, equally spaced in time) and takes its slope at the newest pose;
* ``KalmanVelocityEstimator``: a constant-velocity Kalman filter per coordinate (pusher x, y, block x, y, yaw)
  run over the whole pose history; the filtered velocity at the newest pose is returned.

``benchmarks/velocity_estimator_eval.py`` compares them with MuJoCo's true velocities. They are not used by the
benchmark unless asked for.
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


def _state_with_velocity(poses: np.ndarray, vel: np.ndarray, dt: float) -> np.ndarray:
    """11-D state of the newest pose with the given velocities (pusher vx, vy, block vx, vy, yaw rate)."""
    s = pose_to_state(np.asarray(poses[-2:], np.float32), dt)[-1].astype(np.float64)
    s[VEL_IDX] = vel
    return s.astype(np.float32)


def _coords(poses: np.ndarray) -> np.ndarray:
    """Pose history (T, 6) -> (T, 5): pusher x, y, block x, y and the unwrapped yaw."""
    p = np.asarray(poses, np.float64)
    yaw = np.unwrap(np.arctan2(p[:, 5], p[:, 4]))
    return np.column_stack([p[:, 0:4], yaw])


def savgol_slope_weights(window: int, order: int, dt: float) -> np.ndarray:
    """Weights w (window,) such that ``w @ x[-window:]`` is the slope at the newest sample of a least-squares
    polynomial of degree ``order`` through the last ``window`` samples spaced ``dt`` apart."""
    if order >= window:
        raise ValueError("order must be smaller than window")
    t = (np.arange(window) - (window - 1)) * dt          # newest sample at t = 0
    V = np.vander(t, order + 1, increasing=True)          # columns 1, t, t^2, ...
    return np.linalg.pinv(V)[1]                           # coefficient of t = slope at 0


class SavitzkyGolayVelocityEstimator:
    """Slope at the newest pose of a polynomial fitted to the last ``window`` poses (finite difference before)."""

    def __init__(self, dt: float, window: int = 3, order: int = 2) -> None:
        self.dt, self.window, self.order = float(dt), int(window), int(order)
        self.w = savgol_slope_weights(self.window, self.order, self.dt)

    def state(self, poses: np.ndarray, deltas: np.ndarray | None = None) -> np.ndarray:
        poses = np.asarray(poses, np.float64)
        if len(poses) < self.window:
            return pose_to_state(np.asarray(poses[-2:], np.float32), self.dt)[-1]
        return _state_with_velocity(poses, self.w @ _coords(poses[-self.window:]), self.dt)


class KalmanVelocityEstimator:
    """Constant-velocity Kalman filter per coordinate over the pose history.

    ``accel_std`` is the standard deviation of the unmodelled acceleration (m/s^2, rad/s^2 for the yaw) and
    ``pos_std`` that of the pose measurement (m, rad). The filter starts at the first pose with zero velocity.
    """

    def __init__(self, dt: float, accel_std: float = 2.0, pos_std: float = 1e-4) -> None:
        self.dt, self.q, self.r = float(dt), float(accel_std) ** 2, float(pos_std) ** 2

    def velocities(self, poses: np.ndarray) -> np.ndarray:
        """Filtered velocities (T, 5) for every pose of the history."""
        z = _coords(poses)
        T, n = z.shape
        dt = self.dt
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x = np.zeros((n, 2))
        x[:, 0] = z[0]
        P = np.tile(np.diag([self.r, 1.0]), (n, 1, 1))
        out = np.zeros((T, n))
        for t in range(1, T):
            x = x @ F.T
            P = F @ P @ F.T + Q
            S = P[:, 0, 0] + self.r
            K = P[:, :, 0] / S[:, None]                      # (n, 2)
            x = x + K * (z[t] - x[:, 0])[:, None]
            P = P - K[:, :, None] * P[:, 0:1, :]
            out[t] = x[:, 1]
        return out

    def state(self, poses: np.ndarray, deltas: np.ndarray | None = None) -> np.ndarray:
        poses = np.asarray(poses, np.float64)
        if len(poses) < 2:
            return pose_to_state(np.asarray(poses, np.float32), self.dt)[-1]
        return _state_with_velocity(poses, self.velocities(poses)[-1], self.dt)


def fit_pusher_map(xml_path: str | Path | None = None, n_substeps: int = 10) -> dict:
    """The pusher's one-step response, measured in MuJoCo with contacts switched off.

    The pusher is a position-controlled slide joint pair, so without contact one control step is affine:
    ``dx = alpha * v0 + beta * du`` and ``v1 = gamma * v0 + delta * du``, with ``v0`` the velocity at the start
    of the step, ``du`` the change of the actuator target and ``v1`` the velocity at the end. The four numbers
    are read off three short simulations; ``check`` is the error of the affine map on a fourth.
    """
    import mujoco

    from modo_sim.physics.mujoco_backend import MujocoBackend

    b = MujocoBackend(xml_path=xml_path)
    m, q, v = b.model, b._qpos_idx, b._dof_idx
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)  # this backend is used for the fit only
    d = mujoco.MjData(m)

    def sim(x0: float, v0: float, du: float) -> tuple[float, float]:
        mujoco.mj_resetData(m, d)
        d.qpos[q["pusher_x"]], d.qvel[v["pusher_x"]] = x0, v0
        d.ctrl[0], d.ctrl[1] = x0 + du, 0.0
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=int(n_substeps))
        return float(d.qpos[q["pusher_x"]] - x0), float(d.qvel[v["pusher_x"]])

    dx0, v00 = sim(0.0, 0.0, 0.0)
    dxv, vv = sim(0.0, 0.1, 0.0)
    dxu, vu = sim(0.0, 0.0, 0.01)
    out = {"alpha": (dxv - dx0) / 0.1, "beta": (dxu - dx0) / 0.01, "gamma": (vv - v00) / 0.1,
           "delta": (vu - v00) / 0.01, "dt": b.dt * n_substeps, "action_scale": b.action_scale,
           "workspace_limit": b.workspace_limit}
    dxc, vc = sim(0.05, 0.2, -0.015)
    out["check"] = abs(dxc - (out["alpha"] * 0.2 + out["beta"] * -0.015)) + abs(vc - (out["gamma"] * 0.2 + out["delta"] * -0.015))
    return out


class ControllerVelocityEstimator:
    """Pusher velocity from the known position controller; block velocity from finite differences.

    A world model returns poses, and a one-step finite difference of the pusher's pose is its mean velocity
    over the step, not the velocity at the end of it that the simulator reports and that policies were
    trained on. The pusher's own dynamics are not part of what a world model has to learn: they follow from
    the executed actions and the controller, which the benchmark knows. This estimator runs the measured
    affine map of ``fit_pusher_map`` forward over the last few executed actions (contact with the block is
    ignored, so during a push the estimate is approximate). It needs no training and uses nothing a world model does not also have: its own poses and the
    executed delta actions.
    """

    def __init__(self, pusher_map: dict | None = None, xml_path: str | Path | None = None, memory: int = 8) -> None:
        self.pm = pusher_map or fit_pusher_map(xml_path)
        self.dt = float(self.pm["dt"])
        self.memory = int(memory)

    def state(self, poses: np.ndarray, deltas: np.ndarray) -> np.ndarray:
        """11-D state for the newest pose; same arguments as ``LinearVelocityEstimator.state``."""
        poses = np.asarray(poses, np.float64)
        deltas = np.asarray(deltas, np.float64).reshape(-1, 2)
        s = pose_to_state(poses[-2:].astype(np.float32), self.dt)[-1].astype(np.float64)
        n = min(self.memory, len(deltas), len(poses) - 1)
        if n < 1:
            return s.astype(np.float32)
        lim, scale = self.pm["workspace_limit"], self.pm["action_scale"]
        first = len(poses) - 1 - n
        v = (poses[first, :2] - poses[first - 1, :2]) / self.dt if first >= 1 else np.zeros(2)
        for i in range(first, len(poses) - 1):
            x0 = poses[i, :2]
            du = np.clip(x0 + np.clip(deltas[i], -1, 1) * scale, -lim, lim) - x0
            v = self.pm["gamma"] * v + self.pm["delta"] * du
        s[2:4] = v
        return s.astype(np.float32)


# Benchmark names for the model-free estimators. Their parameters are fixed here (chosen on dev start states
# 200000-200001, never on the locked test split): Savitzky-Golay window 3, degree 2; Kalman accel_std 2.0,
# pos_std 1e-4.
VELOCITY_ESTIMATORS = {"sg": lambda dt: SavitzkyGolayVelocityEstimator(dt, window=3, order=2),
                       "kalman": lambda dt: KalmanVelocityEstimator(dt, accel_std=2.0, pos_std=1e-4)}
VELOCITY_CHOICES = ["diff", "learned", *VELOCITY_ESTIMATORS, "controller"]


def make_velocity_estimator(name: str, dt: float):
    """The estimator behind ``--velocity sg`` or ``--velocity kalman`` for control step ``dt``."""
    if name not in VELOCITY_ESTIMATORS:
        raise ValueError(f"unknown velocity estimator {name!r}; choose from {sorted(VELOCITY_ESTIMATORS)}")
    return VELOCITY_ESTIMATORS[name](float(dt))
