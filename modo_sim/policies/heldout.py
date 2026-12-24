# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A held-out policy family for the Fidelity Benchmark.

Every world model in the benchmark is trained on random interaction plus, in the "expert" mixes, episodes
of the scripted planner; the Diffusion Policies are trained on the planner's demonstrations. Both evaluated
families therefore visit states the world model has seen. ``ChasePolicy`` moves differently: a reactive rule
that uses only the current state (no simulator, no learned model, no demonstrations). It drives the pusher
to a point behind the block, on the line from the target through the block, pushes the block towards the
target, and when the block is close it pushes off-centre to turn it. A fraction ``eps`` of its actions is
replaced by uniform random moves, which gives a graded family.

It never appears in any training data, so it tests whether a world model's ranking generalises to a policy
family it never saw.
"""

from __future__ import annotations

import numpy as np

WORKSPACE_LIMIT = 0.315  # metres; matches modo_sim.physics.mujoco_backend
ACTION_SCALE = 0.02  # metres per unit delta action


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class ChaseRule:
    """Deterministic part of the policy: one 2-D delta action (in [-1, 1]) from an 11-D state."""

    def __init__(self, standoff: float = 0.13, align_tol: float = 0.035, near: float = 0.04, lever: float = 0.07):
        self.standoff, self.align_tol, self.near, self.lever = standoff, align_tol, near, lever

    def __call__(self, s: np.ndarray) -> np.ndarray:
        pusher, block = np.asarray(s[0:2], float), np.asarray(s[4:6], float)
        yaw = float(np.arctan2(s[7], s[6]))
        to_target = -block
        dist = float(np.linalg.norm(to_target))
        if dist > self.near:
            u = to_target / dist  # push direction
            goal = block - self.standoff * u  # stand-off point behind the block
        else:
            # close to the target: push off-centre, perpendicular to the T's axis, to cancel the yaw error
            err = _wrap(yaw)
            if abs(err) < 0.05:
                return np.zeros(2)
            side = np.array([np.cos(yaw), np.sin(yaw)]) * self.lever * np.sign(err)
            u = np.array([-np.sin(yaw), np.cos(yaw)])
            goal = block + side - self.standoff * u
        off = goal - pusher
        # perpendicular distance of the pusher from the push line through the block
        rel = pusher - block
        lateral = abs(rel[0] * u[1] - rel[1] * u[0])
        behind = float(rel @ u) < 0
        if np.linalg.norm(off) > self.align_tol and not (behind and lateral < self.align_tol):
            if not behind and lateral < self.standoff:
                # in front of the block: go round it sideways first, so the pusher does not drag it backwards
                perp = np.array([-u[1], u[0]])
                perp = perp if rel @ perp >= 0 else -perp
                off = block + perp * self.standoff - pusher
            move = off
        else:
            move = u * ACTION_SCALE  # aligned behind the block: push through
        return np.clip(move / ACTION_SCALE, -1.0, 1.0)


class ChasePolicy:
    """Chase rule with a fraction ``eps`` of random actions; same call convention as the benchmark policies
    (a history of 11-D states in, a normalised position target out)."""

    def __init__(self, eps: float = 0.0) -> None:
        self.eps = float(eps)
        self.name = f"chase_eps{self.eps:g}"
        self.rule = ChaseRule()

    def reset(self, seed: int) -> None:
        self.queue: list = []
        self.rng = np.random.default_rng(20_000 + seed)

    def __call__(self, history) -> np.ndarray:
        s = np.asarray(history[-1], np.float64)
        delta = self.rule(s)
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1.0, 1.0, 2)
        target = s[:2] + delta * ACTION_SCALE
        return np.clip(target / WORKSPACE_LIMIT, -1.0, 1.0).astype(np.float32)


# T keypoints in the block frame (bar ends, junction, stem tip), metres; the target T sits at the origin, yaw 0
T_KEYPOINTS = np.array([[-0.09, 0.044], [0.09, 0.044], [0.0, 0.044], [0.0, -0.11]])


class CEMPlanner:
    """A sampling planner of another algorithm than the scripted expert: cross-entropy method over raw
    delta-action sequences, rolled out on its own MuJoCo copy synced to the observed state.

    Cost: mean distance of four T keypoints from their target positions after the horizon, plus a small
    term that draws the pusher towards the block. No push primitives, no contact points, no expert data.
    Like the scripted expert it plans with a true-physics internal model (also inside a world model).
    """

    def __init__(self, xml_path=None, horizon: int = 20, samples: int = 48, iters: int = 3, elites: int = 8,
                 replan: int = 5, approach_weight: float = 0.5) -> None:
        from modo_sim.physics.mujoco_backend import MujocoBackend

        self.b = MujocoBackend(xml_path=xml_path)
        self.h, self.n, self.iters, self.k, self.replan = horizon, samples, iters, elites, replan
        self.w = approach_weight

    def reset(self, seed: int) -> None:
        self.b.reset(seed=seed)
        self.rng = np.random.default_rng(30_000 + seed)
        self.plan: list = []
        self.mean = np.zeros((self.h, 2))

    def _sync(self, s: np.ndarray) -> None:
        import mujoco

        b, d, q, v = self.b, self.b.data, self.b._qpos_idx, self.b._dof_idx
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        d.ctrl[0], d.ctrl[1] = s[0], s[1]
        d.qacc_warmstart[:] = 0.0  # no memory of earlier samples: same state in, same plan out
        d.time = 0.0
        mujoco.mj_forward(b.model, d)

    def _cost(self) -> float:
        xy, yaw, _ = self.b.get_t_block_state()
        c, sn = np.cos(yaw), np.sin(yaw)
        kp = T_KEYPOINTS @ np.array([[c, sn], [-sn, c]]) + np.asarray(xy)[:2]
        err = float(np.linalg.norm(kp - T_KEYPOINTS, axis=1).mean())
        pusher = self.b.data.qpos[[self.b._qpos_idx["pusher_x"], self.b._qpos_idx["pusher_y"]]]
        return err + self.w * max(0.0, float(np.linalg.norm(pusher - np.asarray(xy)[:2])) - 0.1)

    def _optimise(self, s: np.ndarray) -> np.ndarray:
        import mujoco

        d, m = self.b.data, self.b.model
        mean, std = np.vstack([self.mean[self.replan:], np.zeros((self.replan, 2))]), np.full((self.h, 2), 0.6)
        for _ in range(self.iters):
            seqs = np.clip(mean + std * self.rng.standard_normal((self.n, self.h, 2)), -1.0, 1.0)
            costs = np.empty(self.n)
            for i in range(self.n):
                self._sync(s)
                for a in seqs[i]:
                    self.b.apply_action(a)
                    mujoco.mj_step(m, d, nstep=10)
                costs[i] = self._cost()
            elite = seqs[np.argsort(costs)[: self.k]]
            mean, std = elite.mean(0), elite.std(0) + 0.05
        self.mean = mean
        return mean

    def __call__(self, s: np.ndarray) -> np.ndarray:
        if not self.plan:
            # float32 first: physics and an imagined rollout then hand the planner the same bits
            self.plan = list(self._optimise(np.asarray(s, np.float32).astype(np.float64))[: self.replan])
        return self.plan.pop(0)


class PlannerPolicy:
    """CEM planner with a fraction ``eps`` of random actions (benchmark call convention)."""

    def __init__(self, eps: float = 0.0, xml_path=None) -> None:
        self.eps = float(eps)
        self.name = f"cem_eps{self.eps:g}"
        self.planner = CEMPlanner(xml_path=xml_path)

    def reset(self, seed: int) -> None:
        self.queue: list = []
        self.planner.reset(seed)
        self.rng = np.random.default_rng(40_000 + seed)

    def __call__(self, history) -> np.ndarray:
        s = np.asarray(history[-1], np.float64)
        delta = self.planner(s)
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1.0, 1.0, 2)
            self.planner.plan = []  # replan from the new state
        target = s[:2] + np.asarray(delta) * ACTION_SCALE
        return np.clip(target / WORKSPACE_LIMIT, -1.0, 1.0).astype(np.float32)
