# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Two more scripted policy families for the Push-T pool: scheduled-noise expert and short-horizon MPC.

Both act on the 11-D state history like the other benchmark policies and return a position action, and both are
deterministic for a given episode seed.

``ScheduledExpertPolicy`` (spec ``("sched", kind, eps)``): the scripted expert whose noise level changes during
the episode, so its mistakes come at a particular phase rather than uniformly. ``kind`` is

- ``ramp``: noise grows linearly from 0 to ``eps`` over ``SCHEDULE_STEPS`` steps (good start, sloppy finish),
- ``decay``: noise falls linearly from ``eps`` to 0 (sloppy start, careful finish),
- ``burst``: noise ``eps`` during steps 50 to 99, none otherwise (one bad phase mid-episode),
- ``late``: no noise for the first 75 steps, then ``eps`` (stops trying once the block is close).

``ShootingMPCPolicy`` (spec ``("mpc", samples, horizon)``): random-shooting model-predictive control on its own
MuJoCo copy of the scene, synced to the observed state. Every ``EXECUTE`` steps it samples ``samples`` smooth
delta-action sequences of ``horizon`` steps, simulates each, and keeps the one whose end state has the lowest
cost (T-corner distance to the target plus a term that pulls the pusher to the block). It plans much less than
the expert, so ``samples`` and ``horizon`` set its quality.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from modo_sim.bench.fidelity import ExpertPolicy, Policy

SCHEDULE_STEPS = 150
SCHEDULES = ("ramp", "decay", "burst", "late")
EXECUTE = 4  # MPC actions executed before replanning


def schedule_eps(kind: str, eps: float, step: int) -> float:
    """The noise level of schedule ``kind`` at episode step ``step`` (0-based)."""
    frac = min(step / SCHEDULE_STEPS, 1.0)
    if kind == "ramp":
        return eps * frac
    if kind == "decay":
        return eps * (1.0 - frac)
    if kind == "burst":
        return eps if 50 <= step < 100 else 0.0
    if kind == "late":
        return eps if step >= 75 else 0.0
    raise ValueError(f"schedule must be one of {SCHEDULES}, got {kind!r}")


class ScheduledExpertPolicy(ExpertPolicy):
    """The scripted expert with a noise level that follows a schedule over the episode."""

    def __init__(self, kind: str, eps: float, xml_path: str | Path | None = None) -> None:
        schedule_eps(kind, eps, 0)  # validates kind
        super().__init__(eps, xml_path)
        self.kind = kind
        self.name = f"sched_{kind}{self.eps:g}"

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.rng = np.random.default_rng(30_000 + seed)
        self.step = 0

    def __call__(self, history):
        s = np.asarray(history[-1], np.float64)
        self._sync(s)
        delta = self.expert()
        if self.rng.random() < schedule_eps(self.kind, self.eps, self.step):
            delta = self.rng.uniform(-1, 1, 2)
            self.expert.reset()  # the plan no longer matches the state: replan next step
        self.step += 1
        target = s[:2] + np.asarray(delta, np.float64) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


class ShootingMPCPolicy(ExpertPolicy):
    """Random-shooting MPC: sample smooth action sequences, simulate them, execute the best one's start."""

    approach_weight = 0.5  # cost per metre of pusher-to-block distance beyond reach

    def __init__(self, samples: int, horizon: int, xml_path: str | Path | None = None) -> None:
        super().__init__(0.0, xml_path)
        self.samples, self.horizon = int(samples), int(horizon)
        self.name = f"mpc_n{self.samples}_h{self.horizon}"
        self._sim = mujoco.MjData(self.b.model)

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.rng = np.random.default_rng(40_000 + seed)
        self.queue: list[np.ndarray] = []
        self.prev = np.zeros((self.horizon, 2))

    def _sequences(self) -> np.ndarray:
        """``samples`` delta-action sequences: the shifted previous plan plus smooth random ones."""
        n, h = self.samples, self.horizon
        knots = self.rng.uniform(-1, 1, (n, 3, 2))  # piecewise-linear through 3 knots
        t = np.linspace(0, 2, h)
        lo = np.minimum(t.astype(int), 1)
        w = (t - lo)[None, :, None]
        seq = knots[:, lo] * (1 - w) + knots[:, lo + 1] * w
        seq[0] = np.concatenate([self.prev[EXECUTE:], np.repeat(self.prev[-1:], EXECUTE, 0)])[:h]
        return np.clip(seq, -1, 1)

    def _cost(self, d: mujoco.MjData) -> float:
        e = self.expert
        pusher = np.array([d.qpos[e._px], d.qpos[e._py]])
        block = np.array([d.qpos[e._qx], d.qpos[e._qy]])
        reach = max(0.0, float(np.linalg.norm(pusher - block)) - 0.06)
        return e._keypoint_error(d) + self.approach_weight * reach

    def __call__(self, history):
        s = np.asarray(history[-1], np.float64)
        if not self.queue:
            self._sync(s)
            seqs = self._sequences()
            costs = np.empty(len(seqs))
            for i, seq in enumerate(seqs):
                mujoco.mj_copyData(self._sim, self.b.model, self.b.data)
                for a in seq:
                    self.b.step(a, n_substeps=self.expert.n_substeps, data=self._sim)
                costs[i] = self._cost(self._sim)
            best = seqs[int(np.argmin(costs))]
            self.prev = best
            self.queue = list(best[:EXECUTE])
        delta = self.queue.pop(0)
        target = s[:2] + np.asarray(delta, np.float64) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


def make_extra_policy(spec: tuple, xml_path: str | Path | None = None) -> Policy:
    """Build ``("sched", kind, eps)`` or ``("mpc", samples, horizon)``."""
    if spec[0] == "sched":
        return ScheduledExpertPolicy(spec[1], spec[2], xml_path)
    if spec[0] == "mpc":
        return ShootingMPCPolicy(spec[1], spec[2], xml_path)
    raise ValueError(f"unknown policy spec {spec!r}")


__all__ = ["SCHEDULES", "ScheduledExpertPolicy", "ShootingMPCPolicy", "make_extra_policy", "schedule_eps"]
