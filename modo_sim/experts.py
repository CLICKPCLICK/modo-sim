# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for ModoPushT-v0.

``PushTExpert`` is a privileged planner: it reads the true simulator state and, at
each decision point, imagines candidate pushes in a scratch copy of the MuJoCo
state, then executes the best one. It is meant for demos, sanity checks and
generating demonstration datasets, not as a learned policy.

Each candidate push is a primitive:
  1. leave the block radially, travel around it at a safe radius if needed,
  2. move to a stand-off point outside a chosen contact point on the T outline,
  3. push a chosen depth (millimetres to centimetres) past first contact along the
     inward normal, then back off slightly.
Far from the goal, candidates are scored by ``distance + angle_weight * |angle error|``;
once the T corners are within ``fine_threshold`` of the target, by ``1 - coverage``
(the success metric) with denser contact points. Each rollout waits for the block
to settle, and a small per-step penalty makes faster solutions win ties.
"""

from __future__ import annotations

import os
from typing import Any

import mujoco
import numpy as np

from modo_sim.physics.mujoco_backend import MujocoBackend

PUSHER_RADIUS = 0.022


def t_outline_contacts(
    boxes: list[tuple[np.ndarray, np.ndarray]], spacing: float = 0.05, inset: float = 0.15
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contact points and outward normals on the outer outline of a union of boxes.

    Points on a box side that fall inside another box (shared, interior edges) are
    dropped, so only the exposed outline of the T is used.
    """

    def inside_other(pt: np.ndarray, skip: int) -> bool:
        for j, (c, h) in enumerate(boxes):
            if j != skip and np.all(np.abs(pt - c) < h - 1e-6):
                return True
        return False

    contacts: list[tuple[np.ndarray, np.ndarray]] = []
    for i, (c, h) in enumerate(boxes):
        sides = [
            (c + [-h[0], h[1]], c + [h[0], h[1]], np.array([0.0, 1.0])),
            (c + [-h[0], -h[1]], c + [h[0], -h[1]], np.array([0.0, -1.0])),
            (c + [-h[0], -h[1]], c + [-h[0], h[1]], np.array([-1.0, 0.0])),
            (c + [h[0], -h[1]], c + [h[0], h[1]], np.array([1.0, 0.0])),
        ]
        for p0, p1, n in sides:
            length = float(np.linalg.norm(p1 - p0))
            k = max(1, int(round(length / spacing)))
            for f in np.linspace(inset, 1.0 - inset, k):
                pt = p0 + f * (p1 - p0)
                # Probe just outside the side: if that is inside another box, the side is interior.
                if not inside_other(pt + 0.004 * n, i):
                    contacts.append((pt, n))
    return contacts


class PushTExpert:
    """Privileged push-primitive planner that solves ModoPushT-v0.

    Usage::

        env = gym.make("ModoPushT-v0", obs_mode="state")
        obs, info = env.reset(seed=0)
        expert = PushTExpert(env.unwrapped.backend)
        action = expert(obs)
    """

    def __init__(
        self,
        backend: MujocoBackend,
        push_depths: tuple[float, ...] = (0.002, 0.005, 0.01, 0.025, 0.06, 0.12),
        fine_threshold: float = 0.03,
        clearance: float = 0.15,
        angle_weight: float = 0.15,
        step_penalty: float = 4e-4,
        n_substeps: int = 10,
        workers: int | None = None,
    ) -> None:
        self.b = backend
        # The candidate (contact, route) searches can run in ``workers`` processes (MODO_PLANNER_WORKERS when None;
        # default 1, the serial search). Each worker gets the full integration state of the live simulation
        # (warm start included) and the model's tunable parameters, so its rollouts are bit-identical; results are
        # compared in the serial order with the same tie rule, so the chosen plan does not change.
        self.workers = max(1, int(os.environ.get("MODO_PLANNER_WORKERS", "1") if workers is None else workers))
        self._settings = {"push_depths": tuple(push_depths), "fine_threshold": fine_threshold, "clearance": clearance,
                          "angle_weight": angle_weight, "step_penalty": step_penalty, "n_substeps": n_substeps}
        self.push_depths = push_depths
        self.fine_threshold = fine_threshold
        self.clearance = clearance
        self.angle_weight = angle_weight
        self.step_penalty = step_penalty
        self.n_substeps = n_substeps
        self.coarse_contacts = t_outline_contacts(backend.t_boxes)
        self.fine_contacts = t_outline_contacts(backend.t_boxes, spacing=0.02, inset=0.08)
        self._sim = mujoco.MjData(backend.model)
        self._snapshot = mujoco.MjData(backend.model)   # state at the stand-off point, shared by the push depths
        q = backend._qpos_idx
        self._qx, self._qy, self._qt = q["t_x"], q["t_y"], q["t_yaw"]
        self._px, self._py = q["pusher_x"], q["pusher_y"]
        v = backend._dof_idx
        self._qvx, self._qvy, self._qvt = v["t_x"], v["t_y"], v["t_yaw"]
        # Outline corners of the T in the block frame, used for the fine-stage cost.
        self._keypoints = np.array(
            [c + np.array([sx * h[0], sy * h[1]]) for c, h in backend.t_boxes for sx in (-1, 1) for sy in (-1, 1)]
        )
        self._fine = False
        self._plan: list[np.ndarray] = []
        self._retreated = False

    def reset(self) -> None:
        """Forget any partly executed plan (call after ``env.reset``)."""
        self._plan = []
        self._retreated = False
        self._fine = False

    # -- helpers on an arbitrary MjData -------------------------------------------------

    def _keypoint_error(self, d: mujoco.MjData) -> float:
        """Mean distance between T corners at the current and the target pose (metres)."""
        target_xy, target_yaw = self.b.get_target_pose()
        th = float(d.qpos[self._qt])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        rot_g = np.array([[np.cos(target_yaw), -np.sin(target_yaw)], [np.sin(target_yaw), np.cos(target_yaw)]])
        cur = self._keypoints @ rot.T + np.array([d.qpos[self._qx], d.qpos[self._qy]])
        goal = self._keypoints @ rot_g.T + target_xy
        return float(np.mean(np.linalg.norm(cur - goal, axis=1)))

    def _cost(self, d: mujoco.MjData) -> float:
        # Near the goal, score by the success metric itself (target coverage).
        if self._fine:
            t_xy = np.array([d.qpos[self._qx], d.qpos[self._qy]])
            coverage, _ = self.b.coverage_from_pose(t_xy, float(d.qpos[self._qt]))
            return 1.0 - coverage
        target_xy, target_yaw = self.b.get_target_pose()
        dist = float(np.hypot(d.qpos[self._qx] - target_xy[0], d.qpos[self._qy] - target_xy[1]))
        err = d.qpos[self._qt] - target_yaw
        return dist + self.angle_weight * abs(float(np.arctan2(np.sin(err), np.cos(err))))

    def _pusher(self, d: mujoco.MjData) -> np.ndarray:
        return np.array([d.qpos[self._px], d.qpos[self._py]])

    def _block(self, d: mujoco.MjData) -> tuple[np.ndarray, float]:
        return np.array([d.qpos[self._qx], d.qpos[self._qy]]), float(d.qpos[self._qt])

    def _goto(
        self, d: mujoco.MjData, waypoint: np.ndarray, acts: list[np.ndarray], max_steps: int = 40, tol: float = 0.006
    ) -> bool:
        lim = self.b.workspace_limit - 0.01
        waypoint = np.clip(waypoint, -lim, lim)
        wx, wy = float(waypoint[0]), float(waypoint[1])
        scale, qpos, px, py = self.b.action_scale, d.qpos, self._px, self._py
        for _ in range(max_steps):
            delta = np.array([wx - qpos[px], wy - qpos[py]])
            if np.linalg.norm(delta) < tol:
                return True
            # Elementwise clip on Python floats: the same values as np.clip, at a fraction of its cost (issue #444).
            a = np.array([min(max(delta[0] / scale, -1.0), 1.0), min(max(delta[1] / scale, -1.0), 1.0)])
            acts.append(a)
            self.b.step(a, n_substeps=self.n_substeps, data=d)
        return False

    def _approach(self, contact: np.ndarray, normal: np.ndarray, route: str, d: mujoco.MjData | None = None):
        """Simulate the way to the stand-off point; None if it is not reached, else what the push needs.

        The push depths of one contact and route share this part, so ``_best_plan`` simulates it once and
        restarts every depth from a copy of the state at the stand-off point (issue #146). MuJoCo is
        deterministic given the full ``MjData``, so this gives exactly the same rollouts as simulating the
        approach again for every depth.
        """
        d = self._sim if d is None else d
        mujoco.mj_copyData(d, self.b.model, self.b.data)
        c, th = self._block(d)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        n_world = rot @ normal
        standoff = c + rot @ contact + n_world * (PUSHER_RADIUS + 0.025)
        acts: list[np.ndarray] = []

        if route != "direct":
            p = self._pusher(d)
            a0 = np.arctan2(p[1] - c[1], p[0] - c[0])
            a1 = np.arctan2(standoff[1] - c[1], standoff[0] - c[0])
            da = float(np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0)))
            if route == "long_way":
                da -= np.sign(da) * 2.0 * np.pi
            r = max(self.clearance, float(np.linalg.norm(p - c)))
            self._goto(d, c + r * np.array([np.cos(a0), np.sin(a0)]), acts, max_steps=12, tol=0.01)
            n_wp = int(abs(da) / 0.5) + 1
            for k in range(1, n_wp + 1):
                ang = a0 + da * k / n_wp
                self._goto(d, c + r * np.array([np.cos(ang), np.sin(ang)]), acts, max_steps=20, tol=0.02)

        if not self._goto(d, standoff, acts):
            return None
        return c, rot, n_world, acts

    def _push(self, contact: np.ndarray, approach, depth: float, d: mujoco.MjData | None = None):
        """From the stand-off point in ``d`` (default ``self._sim``): push ``depth`` past contact, back off, settle,
        score."""
        d = self._sim if d is None else d
        c, rot, n_world, prefix = approach
        acts = list(prefix)
        # Push: drive the pusher ``depth`` metres past first contact along the inward normal.
        contact_world = c + rot @ contact
        self._goto(d, contact_world + n_world * (PUSHER_RADIUS - depth), acts, max_steps=20, tol=0.002)
        back = np.clip(n_world, -1.0, 1.0)
        for _ in range(2):  # back off so the next approach starts clear of the block
            acts.append(back)
            self.b.step(back, n_substeps=self.n_substeps, data=d)
        for _ in range(6):  # let the block come to rest so the score reflects where it stops
            if np.hypot(d.qvel[self._qvx], d.qvel[self._qvy]) < 0.003 and abs(d.qvel[self._qvt]) < 0.03:
                break
            acts.append(np.zeros(2))
            self.b.step(np.zeros(2), n_substeps=self.n_substeps, data=d)
        return self._cost(d) + self.step_penalty * len(acts), acts

    def _rollout(self, contact: np.ndarray, normal: np.ndarray, route: str, depth: float):
        """One candidate plan, simulated from the live state: (score, actions) or None."""
        approach = self._approach(contact, normal, route)
        return None if approach is None else self._push(contact, approach, depth)

    def _jobs(self) -> list:
        contacts = self.fine_contacts if self._fine else self.coarse_contacts
        return [(c, n, r) for c, n in contacts for r in ("direct", "short_way", "long_way")]

    def _candidate(self, contact: np.ndarray, normal: np.ndarray, route: str) -> list:
        """(score, actions) for every push depth of one (contact, route); [] if the approach fails."""
        approach = self._approach(contact, normal, route)
        if approach is None:
            return []
        mujoco.mj_copyData(self._snapshot, self.b.model, self._sim)
        out = []
        for depth in self.push_depths:
            mujoco.mj_copyData(self._sim, self.b.model, self._snapshot)
            out.append(self._push(contact, approach, depth))
        return out

    def _best_plan_parallel(self):
        pool = _planner_pool(self.workers, str(self.b.xml_path), self._settings)
        state = _integration_state(self.b)
        params = {k: getattr(self.b.model, k).copy() for k in _MODEL_FIELDS}
        n_jobs = len(self._jobs())
        parts = [list(range(k, n_jobs, self.workers)) for k in range(self.workers)]
        futures = [pool.submit(_planner_worker_run, state, params, self._fine, idx) for idx in parts]
        results: list = [None] * n_jobs
        for idx, fut in zip(parts, futures):
            for i, r in zip(idx, fut.result()):
                results[i] = r
        best = None
        for res in results:       # the serial order and tie rule: identical choice
            for result in res:
                if best is None or result[0] < best[0]:
                    best = result
        return best

    def _best_plan(self):
        if self.workers > 1:
            return self._best_plan_parallel()
        best = None
        contacts = self.fine_contacts if self._fine else self.coarse_contacts
        snapshot = self._snapshot
        for contact, normal in contacts:
            for route in ("direct", "short_way", "long_way"):
                approach = self._approach(contact, normal, route)
                if approach is None:
                    continue
                mujoco.mj_copyData(snapshot, self.b.model, self._sim)
                for depth in self.push_depths:
                    mujoco.mj_copyData(self._sim, self.b.model, snapshot)
                    result = self._push(contact, approach, depth)
                    if best is None or result[0] < best[0]:
                        best = result
        return best

    def _retreat(self) -> list[np.ndarray]:
        d = self._sim
        mujoco.mj_copyData(d, self.b.model, self.b.data)
        c, _ = self._block(d)
        p = self._pusher(d)
        u = (p - c) / max(float(np.linalg.norm(p - c)), 1e-6)
        acts: list[np.ndarray] = []
        self._goto(d, c + (self.clearance + 0.03) * u, acts, max_steps=10, tol=0.01)
        return acts or [np.zeros(2)]

    # -- public API ---------------------------------------------------------------------

    def __call__(self, obs: Any = None) -> np.ndarray:
        """Return the next action. ``obs`` is accepted for API symmetry but unused."""
        if not self._plan:
            self._fine = self._keypoint_error(self.b.data) < self.fine_threshold
            current = self._cost(self.b.data)
            best = self._best_plan()
            if best is None or best[0] >= current - 1e-3:
                # No push improves things from here: step back once, then replan.
                if not self._retreated:
                    self._plan = self._retreat()
                    self._retreated = True
                else:
                    self._plan = list(best[1]) if best else [np.zeros(2)]
                    self._retreated = False
            else:
                self._plan = list(best[1])
                self._retreated = False
        return np.asarray(self._plan.pop(0), dtype=np.float32)


# ---------------------------------------------------------------------------- parallel candidate search (opt-in)

# Model parameters that environments change at run time (domain randomisation); sent to the workers with each call.
_MODEL_FIELDS = ("body_mass", "body_inertia", "dof_frictionloss", "dof_damping", "geom_friction")
_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_POOLS: dict = {}
_WORKER: PushTExpert | None = None


def _integration_state(backend: MujocoBackend) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(backend.model, _STATE_SPEC))
    mujoco.mj_getState(backend.model, backend.data, state, _STATE_SPEC)
    return state


def _planner_worker_init(xml_path: str, settings: dict) -> None:
    global _WORKER
    _WORKER = PushTExpert(MujocoBackend(xml_path=xml_path), workers=1, **settings)


def _planner_worker_run(state: np.ndarray, params: dict, fine: bool, indices: list[int]) -> list:
    ex = _WORKER
    assert ex is not None
    for k, v in params.items():
        getattr(ex.b.model, k)[:] = v
    mujoco.mj_setState(ex.b.model, ex.b.data, state, _STATE_SPEC)
    ex._fine = fine
    jobs = ex._jobs()
    return [ex._candidate(*jobs[i]) for i in indices]


def _planner_pool(workers: int, xml_path: str, settings: dict):
    """A process pool per (workers, scene, settings), started once and reused by every planner in this process."""
    key = (workers, xml_path, tuple(sorted(settings.items())))
    if key not in _POOLS:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        _POOLS[key] = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                          initializer=_planner_worker_init, initargs=(xml_path, settings))
    return _POOLS[key]


__all__ = ["PushTExpert", "t_outline_contacts"]
