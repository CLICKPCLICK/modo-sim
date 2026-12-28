# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A simple actuator model of a real pusher, fitted from commanded and achieved motion (issue #464).

Real pushers do not reach commanded positions exactly: they move a fraction of the command, late, smoothed, and
with noise. Per axis, with ``u_t`` the commanded displacement at step ``t`` and ``y_t`` the achieved one::

    y_t = a * y_{t-1} + (1 - a) * g * u_{t-d} + e_t,      e_t ~ N(0, sigma^2)

``g`` is the gain (the steady-state share of a command that is carried out), ``d`` a delay in whole steps, ``a`` a
first-order lag (0 = none; the time constant is ``-dt / ln a``) and ``sigma`` the noise. :func:`fit` finds them by
least squares for each delay up to ``max_delay`` and keeps, among the physically sensible fits (a positive command
coefficient and ``0 <= a < 1``), the delay with the smallest residual; if none is sensible, a pure gain (``a = 0``).
:meth:`ActuatorModel.at_rate` converts a model fitted at one rate (the real Push-T data: 10 Hz) to another (Modo's
50 Hz control), keeping the delay and the time constant in seconds. :class:`Actuator` applies a model step by step;
the environments use it with ``gym.make(..., actuator=model.to_dict())`` (default: none, the environment as before).

The real Push-T dataset of Diffusion Policy logs both sides: ``action[:2]`` is the commanded pusher displacement per
frame and ``observation.state[:2]`` the pusher position (``modo_sim.real.lerobot`` reads both).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class ActuatorModel:
    gain: float = 1.0
    delay: int = 0          # steps
    lag: float = 0.0        # a in [0, 1)
    noise: float = 0.0      # metres per step (standard deviation)
    rate_hz: float = 50.0

    def __post_init__(self) -> None:
        if self.delay < 0 or not 0.0 <= self.lag < 1.0 or self.noise < 0 or self.rate_hz <= 0:
            raise ValueError(f"invalid actuator model {self}")

    @property
    def time_constant_s(self) -> float:
        return 0.0 if self.lag == 0 else -1.0 / (self.rate_hz * math.log(self.lag))

    def at_rate(self, rate_hz: float) -> ActuatorModel:
        """The same actuator at another step rate: delay and time constant kept in seconds; the noise of one step's
        displacement scaled so that the noise accumulated over a fixed time is unchanged (independent per step)."""
        k = self.rate_hz / float(rate_hz)                 # old step / new step in time
        lag = self.lag ** k if self.lag > 0 else 0.0
        return ActuatorModel(gain=self.gain, delay=int(round(self.delay * rate_hz / self.rate_hz)), lag=float(lag),
                             noise=float(self.noise * math.sqrt(k)), rate_hz=float(rate_hz))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ActuatorModel:
        return cls(gain=float(d["gain"]), delay=int(d["delay"]), lag=float(d["lag"]), noise=float(d["noise"]),
                   rate_hz=float(d.get("rate_hz", 50.0)))


def _design(u: np.ndarray, y: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows [u_{t-d}, y_{t-1}] -> y_t for one episode and one axis."""
    t0 = max(d, 1)
    if len(y) <= t0:
        return np.zeros((0, 2)), np.zeros(0)
    X = np.column_stack([u[t0 - d:len(u) - d], y[t0 - 1:-1]])
    return X, y[t0:]


def fit(episodes: Iterable[tuple[np.ndarray, np.ndarray]], rate_hz: float, max_delay: int = 4) -> dict[str, Any]:
    """Fit the model to ``(commanded, achieved)`` displacement pairs, each ``(steps, axes)`` (one per episode).

    Both axes share the parameters. Returns ``{"model": ActuatorModel, "per_delay": {d: {rms, coefficients,
    sensible}}, "n": rows, "r2": share of variance explained}``.
    """
    eps = [(np.asarray(u, float).reshape(len(u), -1), np.asarray(y, float).reshape(len(y), -1)) for u, y in episodes]
    if not eps:
        raise ValueError("no episodes")
    per_delay, best = {}, None
    for d in range(max_delay + 1):
        Xs, ys = [], []
        for u, y in eps:
            if u.shape != y.shape:
                raise ValueError("commanded and achieved arrays must have the same shape")
            for ax in range(u.shape[1]):
                X, t = _design(u[:, ax], y[:, ax], d)
                Xs.append(X)
                ys.append(t)
        X, t = np.concatenate(Xs), np.concatenate(ys)
        if len(t) < 3:
            continue
        coef, *_ = np.linalg.lstsq(X, t, rcond=None)
        res = t - X @ coef
        rms = float(np.sqrt(np.mean(res ** 2)))
        stable = bool(coef[0] > 0 and 0.0 <= coef[1] < 1.0)
        per_delay[d] = {"rms": rms, "command_coef": float(coef[0]), "previous_coef": float(coef[1]),
                        "sensible": stable}
        if stable and (best is None or rms < best[0] - 1e-12):
            best = (rms, d, coef, res, t)
        if d == 0:
            u0 = X[:, 0]
            g0 = float(u0 @ t / max(u0 @ u0, 1e-12))
            pure = (float(np.sqrt(np.mean((t - g0 * u0) ** 2))), 0, np.array([g0, 0.0]), t - g0 * u0, t)
    if not per_delay:
        raise ValueError("episodes too short to fit")
    rms, d, (b_u, b_y), res, t = best if best is not None else pure
    lag = float(b_y)
    gain = float(b_u / (1.0 - lag))
    model = ActuatorModel(gain=gain, delay=int(d), lag=lag, noise=float(np.std(res, ddof=2)), rate_hz=float(rate_hz))
    r2 = float(1.0 - np.sum(res ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-12))
    return {"model": model, "per_delay": per_delay, "n": int(len(t)), "r2": r2}


def simulate(model: ActuatorModel, u: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Achieved displacements for commanded displacements ``u`` ``(steps, axes)``, starting at rest."""
    act = Actuator(model, rng or np.random.default_rng(0), axes=np.asarray(u).reshape(len(u), -1).shape[1])
    return np.array([act.step(row) for row in np.asarray(u, float).reshape(len(u), -1)])


class Actuator:
    """Applies a model step by step: commanded displacement in, achieved displacement out."""

    def __init__(self, model: ActuatorModel, rng: np.random.Generator, axes: int = 2) -> None:
        self.model, self.rng, self.axes = model, rng, axes
        self.reset()

    def reset(self) -> None:
        self._queue = [np.zeros(self.axes) for _ in range(self.model.delay)]
        self._y = np.zeros(self.axes)

    def step(self, u: np.ndarray) -> np.ndarray:
        m = self.model
        self._queue.append(np.asarray(u, float))
        late = self._queue.pop(0)
        self._y = m.lag * self._y + (1.0 - m.lag) * m.gain * late
        out = self._y + (self.rng.normal(0.0, m.noise, self.axes) if m.noise > 0 else 0.0)
        return out
