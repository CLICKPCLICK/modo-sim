# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo Fidelity Benchmark v0: does a world model rank policies the way physics does?

For every policy in a set (e.g. Diffusion Policy checkpoints of rising quality, plus
"random" and "hold" references) and every start seed:

* **ground truth**: run the policy in MuJoCo (``ModoPushT-v0``) for ``--horizon`` steps;
* **imagination**: start the world model from the same first ``context`` real frames and
  run the *same* policy closed-loop inside it. State-based policies observe the state
  read out of the imagined latents by the world model's probe.

Both runs are scored with the same function (target coverage of the T-block pose), so
the world model can be judged exactly: Spearman/Pearson correlation between imagined
and true policy scores, mean absolute gap, and MMRV (each policy's largest true score
gap to a misordered policy, averaged over all policies).

It also reports *replay fidelity*: each policy's true action sequence is replayed
open-loop in the world model and the imagined T-block position is compared with
MuJoCo's at the same step. Policies whose state distribution differs from the world
model's training data (``pusht_random``) should show larger errors (Hansen & Wang,
2026: hallucination is a data-coverage problem).

Usage:
    python benchmarks/fidelity.py --world-model runs/world_model/wm.pt \
        --policies runs/dp/dp_small_step*.pt --seeds 30 --horizon 150
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Sequence

import gymnasium as gym
import mujoco
import numpy as np
import torch

import modo_sim  # noqa: F401
from modo_sim.neural.world_model import pose_to_state
from modo_sim.env import scene_path
from modo_sim.physics.mujoco_backend import WORKSPACE_LIMIT, MujocoBackend

from modo_sim.bench.world_model_api import WorldModelAPI, load_world_model

from modo_sim.bench.metrics import (  # noqa: F401  re-exported: these used to be defined here
    SUCCESS_COVERAGE, TRIVIAL_POLICIES, _average_ranks, auroc, core_metrics, kendall_tau_b, mmrv, p_better,
    pairwise_agreement, pearson, spearman,
)

if TYPE_CHECKING:
    from modo_sim.neural.velocity import LinearVelocityEstimator

# One physics episode: states (T+1, 11) in metres and m/s, frames (F, H, W, 3) uint8 (all T+1 frames, or the
# first ``keep_frames`` when cached), position actions (T, 2) in [-1, 1] of the workspace, executed delta
# actions (T, 2) in [-1, 1] (1.0 = 2 cm), coverage after each step (T+1,) in [0, 1].
GroundTruth = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# ----------------------------------------------------------------------------- policies


class Policy:
    """Position-action policy acting on a history of 11-D states."""

    name = "policy"

    @property
    def fingerprint(self) -> str:
        """What makes this policy's actions unique; part of the ground-truth cache key.

        Checkpoint policies use the file hash. Scripted policies (planners, chase rule) also carry a hash of the
        source code that decides their actions, so editing a planner does not reuse stale cached rollouts.
        """
        fp = getattr(self, "_fingerprint", self.name)
        src = scripted_source_hash(self)
        return fp if src is None else f"{fp}|src:{src}"

    def reset(self, seed: int) -> None:
        """Start a new episode; ``seed`` fixes any randomness the policy draws during it."""
        self.queue: list[np.ndarray] = []

    def __call__(self, history: list[np.ndarray]) -> np.ndarray:  # returns position action
        raise NotImplementedError


class DiffusionPolicyWrapper(Policy):
    def __init__(self, path: Path) -> None:
        from modo_sim.policies.diffusion import DDPM, load_policy

        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.pol = load_policy(path)
        self.ddpm = DDPM(100)

    def reset(self, seed: int) -> None:
        """Clear the action chunk and seed the diffusion sampler for this episode."""
        self.queue = []
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, history):
        if not self.queue:
            h = [history[0]] * max(0, self.pol.To - len(history)) + list(history[-self.pol.To:])
            o = torch.from_numpy(np.stack(h).astype(np.float32))[None]
            self.queue = list(self.pol.act(o, self.ddpm, 16, self.gen)[0].numpy())
        return np.clip(self.queue.pop(0), -1, 1).astype(np.float32)


class BCPolicyWrapper(Policy):
    """A behaviour-cloning MLP from ``training/train_bc.py`` (state -> delta action) as a policy family.

    It predicts delta actions; they are turned into the position target they command, like the
    scripted expert, so physics and the world model execute the same move.
    """

    def __init__(self, path: Path) -> None:
        from modo_sim.policies.bc import MLPPolicy

        from modo_sim.checkpoints import safe_load

        ck = safe_load(path, map_location="cpu")
        sd = ck["state_dict"]
        self.chunk, self.execute = int(ck.get("chunk", 1)), int(ck.get("execute", 1))
        self.model = MLPPolicy(sd["obs_mean"].shape[0], 2 * self.chunk)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()

    def reset(self, seed: int) -> None:
        """Clear the action chunk; the network is deterministic, so ``seed`` is unused."""
        self.queue = []

    def __call__(self, history):
        s = np.asarray(history[-1], np.float32)
        if not self.queue:
            with torch.no_grad():
                out = self.model(torch.from_numpy(s)[None])[0].numpy()
            self.queue = list(out.reshape(self.chunk, 2)[: self.execute])
        delta = np.clip(self.queue.pop(0), -1, 1).astype(np.float64)
        target = s[:2].astype(np.float64) + delta * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


class RandomPolicy(Policy):
    name = "random"

    def reset(self, seed: int) -> None:
        """Seed the random moves of this episode."""
        self.rng = np.random.default_rng(seed)

    def __call__(self, history):
        cur = history[-1][:2] / WORKSPACE_LIMIT
        return np.clip(cur + self.rng.uniform(-0.06, 0.06, 2), -1, 1).astype(np.float32)


class HoldPolicy(Policy):
    name = "hold"

    def reset(self, seed: int) -> None:
        """Nothing to reset: the policy always commands the pusher's current position."""

    def __call__(self, history):
        return np.clip(history[-1][:2] / 0.315, -1, 1).astype(np.float32)


class ExpertPolicy(Policy):
    """The scripted ModoPushT expert as a second policy family, made worse by epsilon noise.

    It observes only the state history it is given (inside a world model: the probed
    state) and plans on its own MuJoCo copy synced to that state. With probability
    ``eps`` each step's action is replaced by a uniform random delta action, which gives
    a family of policies of graded quality that does not come from imitation learning.
    """

    def __init__(self, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.experts import PushTExpert

        self.eps = float(eps)
        self.name = f"expert_eps{self.eps:g}"
        self.b = MujocoBackend(xml_path=xml_path)
        self.expert = PushTExpert(self.b)

    def reset(self, seed: int) -> None:
        """Reset the planner's MuJoCo copy to the episode's target and seed the noise."""
        self.b.reset(seed=seed)  # same target pose as the episode; the state is synced below
        self.expert.reset()
        self.rng = np.random.default_rng(10_000 + seed)

    def _sync(self, s: np.ndarray) -> None:
        b, d, q, v = self.b, self.b.data, self.b._qpos_idx, self.b._dof_idx
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        d.ctrl[0], d.ctrl[1] = s[0], s[1]
        mujoco.mj_forward(b.model, d)

    def __call__(self, history):
        s = np.asarray(history[-1], np.float64)
        self._sync(s)
        delta = self.expert()
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1, 1, 2)
            self.expert.reset()  # the plan no longer matches the state: replan next step
        target = s[:2] + np.asarray(delta, np.float64) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


# ----------------------------------------------------------------------------- rollouts


def to_delta(pos_action: np.ndarray, pusher_xy: np.ndarray, backend: MujocoBackend) -> np.ndarray:
    """Position action -> the delta action that commands the same target (as far as it can)."""
    target = pos_action * backend.workspace_limit
    return np.clip((target - pusher_xy) / backend.action_scale, -1, 1).astype(np.float32)


# Tasks whose environment draws the target pose at reset (issue #102). For every other task the target is the
# scene's fixed one and none of the code below changes anything.
GOAL_ENVS = ("ModoPushTGoal-v0",)


@functools.lru_cache(maxsize=None)
def episode_target(env_id: str, seed: int) -> tuple[float, float, float] | None:
    """The target pose ``(x, y, yaw)`` the environment draws for ``seed``, or None for a fixed-target task."""
    if env_id not in GOAL_ENVS:
        return None
    env = gym.make(env_id, obs_mode="state").unwrapped
    env.reset(seed=seed)
    xy, yaw = env.backend.get_target_pose()
    env.close()
    return float(xy[0]), float(xy[1]), float(yaw)


def set_backend_target(backend: MujocoBackend, target: tuple[float, float, float]) -> None:
    """Move a backend's target T to ``target`` (as the random-goal environment does at reset)."""
    mid = backend._target_mocap_id
    backend.data.mocap_pos[mid][:2] = target[:2]
    backend.data.mocap_quat[mid] = [np.cos(target[2] / 2), 0.0, 0.0, np.sin(target[2] / 2)]
    mujoco.mj_forward(backend.model, backend.data)


def _planner_backends(policy) -> list:
    """The MuJoCo copies a scripted policy plans on (the expert family and the held-out CEM planner)."""
    found = [getattr(policy, "b", None), getattr(getattr(getattr(policy, "inner", None), "planner", None), "b", None)]
    return [b for b in found if isinstance(b, MujocoBackend)]


def reset_policy(policy: Policy, seed: int, target: tuple[float, float, float] | None = None) -> None:
    """``policy.reset(seed)``, then point its planner copies at the episode's target (random-goal tasks only)."""
    policy.reset(seed)
    if target is not None:
        for b in _planner_backends(policy):
            set_backend_target(b, target)


def coverage_of(backend: MujocoBackend, t_xy, t_yaw: float, target: tuple[float, float, float] | None = None) -> float:
    """Coverage of a T pose: on the backend's own target, or on ``target`` when the task draws one."""
    if target is None:
        return backend.coverage_from_pose(t_xy, t_yaw)[0]
    g_xy, g_yaw = np.asarray(target[:2], np.float64), float(target[2])
    cg, sg, ct, st = np.cos(g_yaw), np.sin(g_yaw), np.cos(t_yaw), np.sin(t_yaw)
    world = backend._coverage_grid @ np.array([[cg, sg], [-sg, cg]]) + g_xy
    local = (world - np.asarray(t_xy, np.float64)) @ np.array([[ct, -st], [st, ct]])
    return float(np.mean(backend.t_contains(local)))


def run_ground_truth(policy: Policy, seed: int, horizon: int, context: int, matched: bool = True,
                     backend: MujocoBackend | None = None, env_id: str = "ModoPushT-v0") -> GroundTruth:
    """Run a policy in MuJoCo from ``seed`` for ``horizon`` steps.

    ``matched=True`` (Fidelity v0.1, default): every position action is executed as the
    delta action a world model receives (a move of at most 2 cm per 20 ms step towards
    the target), so physics and imagination execute exactly the same commands.
    ``matched=False`` (v0): position actions are executed directly; about a fifth of a
    Diffusion Policy's targets are more than 2 cm away and cannot be expressed as one
    delta action, which inflates every world model's error.

    Returns states (T+1, 11), frames (T+1, H, W, 3), position actions (T, 2),
    executed delta actions (T, 2) and coverage (T+1,).
    """
    backend = backend or MujocoBackend()
    mode = "delta" if matched else "position"
    # Unwrapped: keep stepping after success so every policy is scored at the same horizon.
    env = gym.make(env_id, obs_mode="rgb_state", action_mode=mode).unwrapped
    obs, info = env.reset(seed=seed)
    reset_policy(policy, seed, episode_target(env_id, seed))
    states, frames, pos_actions, deltas, covs = [obs["state"]], [obs["rgb"]], [], [], [info["coverage"]]
    for t in range(horizon):
        a = policy(states)
        d = to_delta(a, states[-1][:2], backend)
        obs, _, terminated, _, info = env.step(d if matched else a)
        pos_actions.append(a)
        deltas.append(d)
        states.append(obs["state"])
        frames.append(obs["rgb"])
        covs.append(info["coverage"])
    env.close()
    return np.array(states), np.array(frames), np.array(pos_actions), np.array(deltas), np.array(covs)


def _check_frames(frames, need: int) -> None:
    if len(frames) < need:
        raise ValueError(f"ground truth kept {len(frames)} frames but the hand-over needs {need}; "
                         "use a fresh --gt-cache for a later start")


def _file_sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ground_truth_key(policy: Policy, env_id: str) -> str:
    """Short hash of everything a physics rollout depends on besides seed, horizon and protocol.

    Policy checkpoint content, the scene file, and the modo-sim and MuJoCo versions. A new
    checkpoint saved under an old file name, an edited scene or an upgrade gives a new cache entry.
    """
    import hashlib

    from modo_sim import __version__

    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    scene = scene_path(env_id) or DEFAULT_SCENE_PATH
    parts = [policy.fingerprint, _file_sha256(scene), __version__, mujoco.__version__]
    if env_id in GOAL_ENVS:  # rollouts made before the planners followed the drawn target must not be reused
        parts.append("episode-target")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def cached_ground_truth(cache_dir: Path | None, policy: Policy, seed: int, horizon: int, context: int,
                        matched: bool, backend: MujocoBackend, keep_frames: int = 8,
                        env_id: str = "ModoPushT-v0") -> GroundTruth:
    """``run_ground_truth`` with an on-disk cache (ground truth does not depend on the world model)."""
    path = None
    if cache_dir is not None:
        task = "" if env_id == "ModoPushT-v0" else f"{env_id}__"
        key = _ground_truth_key(policy, env_id)
        path = cache_dir / f"{task}{policy.name}__s{seed}_h{horizon}_{'matched' if matched else 'v0'}_{key}.npz"
        if path.exists():
            z = np.load(path)
            return z["states"], z["frames"], z["pos_actions"], z["deltas"], z["covs"]
    s, f, a, d, c = run_ground_truth(policy, seed, horizon, context, matched, backend, env_id)
    f = f[:max(keep_frames, context)]  # world models only see the context frames
    if path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, states=s, frames=f, pos_actions=a, deltas=d, covs=c)
    return s, f, a, d, c


@torch.no_grad()
def run_imagined(policy: Policy, wm: WorldModelAPI, gt_states: np.ndarray, gt_frames: np.ndarray,
                 gt_pos_actions: np.ndarray, seed: int, horizon: int, backend: MujocoBackend,
                 replay: bool = False, gt_deltas: np.ndarray | None = None,
                 vel_est: LinearVelocityEstimator | None = None,
                 in_step: bool = False, start: int = 0,
                 target: tuple[float, float, float] | None = None,
                 nonfinite: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop (or replayed) rollout inside a world model, scored from its poses.

    With ``gt_deltas`` (matched protocol) the context and replayed actions are exactly the
    delta actions MuJoCo executed.

    ``in_step=False`` (protocol v0.1): the policy is reset when imagination starts, so action
    chunks, noise and planner memory restart while physics kept them. ``in_step=True``
    (protocol v0.2): the policy is fed the context states it saw in physics, so it continues
    exactly where the physics episode was.

    ``start`` > 0 hands over to the world model ``start`` steps into the physics episode, so its
    context frames can already show the block moving (``start=0`` is the standard benchmark).

    ``target`` is the episode's target pose on tasks that draw one (``episode_target``), else None.

    If the world model returns a non-finite pose, the episode stops there: the remaining steps repeat the last
    finite pose with imagined coverage 0 (a fail), and ``True`` is appended to ``nonfinite`` (when given).
    """
    K, S0 = wm.context, start
    _check_frames(gt_frames, S0 + K)
    # The K-1 steps before the hand-over happen in reality (the context); their actions are known.
    if gt_deltas is not None:
        a_ctx = np.asarray(gt_deltas[S0:S0 + K - 1], np.float32).reshape(K - 1, 2)
    else:
        a_ctx = np.array([to_delta(gt_pos_actions[t], gt_states[t][:2], backend) for t in range(S0, S0 + K - 1)],
                         np.float32).reshape(K - 1, 2)
    poses = list(wm.reset(gt_frames[S0:S0 + K], a_ctx, gt_states[S0:S0 + K] if wm.privileged else None))
    dead = not _all_finite(poses)
    if dead:
        poses = _finite_fill(poses)
    reset_policy(policy, seed, target)
    if (in_step or S0 > 0) and not replay:
        for t in range(S0 + K - 1):  # the calls the policy made in physics before the hand-over
            policy(list(gt_states[:t + 1]))
    hist_states = list(gt_states[:S0 + K])
    acts = [np.asarray(x, np.float32) for x in a_ctx]
    covs = []
    for t in range(S0 + K - 1, horizon):
        if dead:  # a non-finite pose ended the episode: hold the last pose, imagined coverage 0
            poses.append(poses[-1])
            covs.append(0.0)
            continue
        if replay:
            pos_a = gt_pos_actions[t]
        else:
            if t == S0 + K - 1 and not in_step:  # v0.1: the policy restarts here
                reset_policy(policy, seed, target)
            pos_a = policy(hist_states)
        if replay and gt_deltas is not None:
            a = gt_deltas[t]
        else:
            a = to_delta(pos_a, poses[-1][:2], backend)
        p = np.asarray(wm.step(a), np.float32)
        if not _all_finite(p):
            dead = True
            poses.append(poses[-1])
            covs.append(0.0)
            continue
        poses.append(p)
        acts.append(np.asarray(a, np.float32))
        if getattr(wm, "true_velocity", False):
            hist_states.append(wm.full_state())
        elif vel_est is not None:
            hist_states.append(vel_est.state(np.stack(poses), np.stack(acts)))
        else:
            hist_states.append(pose_to_state(np.stack(poses[-2:]), backend.dt * 10)[-1])
        yaw = float(np.arctan2(p[5], p[4]))
        covs.append(coverage_of(backend, p[2:4], yaw, target))
    if dead and nonfinite is not None:
        nonfinite.append(True)
    return np.array(poses), np.array(covs)


@torch.no_grad()
def run_imagined_batch(policies: list, wm: WorldModelAPI, gts: list, seeds: list, horizon: int,
                       backend: MujocoBackend, replay: bool = False, matched: bool = True,
                       vel_est: LinearVelocityEstimator | None = None,
                       in_step: bool = False, start: int = 0,
                       targets: list | None = None,
                       nonfinite: list | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """``run_imagined`` for several seeds at once through ``wm.reset_batch`` / ``wm.step_batch``.

    ``policies`` holds one independent policy object per seed; ``gts`` the per-seed ground truth
    ``(states, frames, pos_actions, deltas, covs)``. Each episode sees exactly the inputs it would
    see alone; only the world model's computation is batched. Non-finite poses end an episode as in
    ``run_imagined``; ``nonfinite`` (when given) receives one bool per seed.
    """
    K, B, S0 = wm.context, len(seeds), start
    targets = targets or [None] * B
    S, Fr, A, Dl = ([g[i] for g in gts] for i in range(4))
    for f in Fr:
        _check_frames(f, S0 + K)
    if matched:
        a_ctx = np.stack([np.asarray(d[S0:S0 + K - 1], np.float32).reshape(K - 1, 2) for d in Dl])
    else:
        a_ctx = np.stack([np.array([to_delta(A[b][t], S[b][t][:2], backend) for t in range(S0, S0 + K - 1)],
                                   np.float32).reshape(K - 1, 2) for b in range(B)])
    read = wm.reset_batch(np.stack([f[S0:S0 + K] for f in Fr]), a_ctx,
                          np.stack([s[S0:S0 + K] for s in S]) if wm.privileged else None)
    poses = [list(read[b]) for b in range(B)]
    dead = [not _all_finite(p) for p in poses]
    poses = [_finite_fill(p) if d else p for p, d in zip(poses, dead)]
    hist = [list(S[b][:S0 + K]) for b in range(B)]
    exe = [list(a_ctx[b]) for b in range(B)]
    covs = [[] for _ in range(B)]
    for b, (pol, seed) in enumerate(zip(policies, seeds)):
        reset_policy(pol, seed, targets[b])
        if (in_step or S0 > 0) and not replay:
            for t in range(S0 + K - 1):
                pol(list(S[b][:t + 1]))
    for t in range(S0 + K - 1, horizon):
        acts = []
        for b in range(B):
            if dead[b]:  # the world model still steps this slot, but nothing reads it
                acts.append(np.zeros(2, np.float32))
                continue
            if replay:
                pos_a = A[b][t]
            else:
                if t == S0 + K - 1 and not in_step:
                    reset_policy(policies[b], seeds[b], targets[b])
                pos_a = policies[b](hist[b])
            acts.append(Dl[b][t] if (replay and matched) else to_delta(pos_a, poses[b][-1][:2], backend))
        P = np.asarray(wm.step_batch(np.asarray(acts, np.float32)), np.float32)
        for b in range(B):
            p = P[b]
            if dead[b] or not _all_finite(p):
                dead[b] = True
                poses[b].append(poses[b][-1])
                covs[b].append(0.0)
                continue
            poses[b].append(p)
            exe[b].append(np.asarray(acts[b], np.float32))
            if vel_est is not None:
                hist[b].append(vel_est.state(np.stack(poses[b]), np.stack(exe[b])))
            else:
                hist[b].append(pose_to_state(np.stack(poses[b][-2:]), backend.dt * 10)[-1])
            covs[b].append(coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4])), targets[b]))
    if nonfinite is not None:
        nonfinite.extend(dead)
    return [np.array(p) for p in poses], [np.array(c) for c in covs]


def _all_finite(poses) -> bool:
    return bool(np.all(np.isfinite(np.asarray(poses, np.float64))))


def _finite_fill(poses) -> list:
    """Replace non-finite context poses so a dead episode can still be held (it is scored 0 anyway)."""
    return [np.where(np.isfinite(p), p, 0.0).astype(np.float32) for p in poses]


def clone_policy(spec: tuple, pol: Policy, xml_path: str | Path | None = None) -> Policy:
    """An independent policy object for another seed (the scripted expert owns a simulator)."""
    import copy

    return make_policy(spec, xml_path) if spec[0] in STATEFUL_KINDS else copy.copy(pol)


# ----------------------------------------------------------------------------- metrics


def _git_commit() -> str:
    """The modo-sim commit the result came from, if the code runs from a git checkout."""
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class HeldOutPolicy(Policy):
    """A policy of the held-out family (modo_sim.policies.heldout): never in any world model's training data."""

    def __init__(self, kind: str, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.policies.heldout import ChasePolicy, PlannerPolicy

        self.inner = PlannerPolicy(eps, xml_path) if kind == "cem" else ChasePolicy(eps)
        self.name = self.inner.name

    def reset(self, seed: int) -> None:
        """Reset the wrapped planner or chase rule for a new episode."""
        self.queue = []
        self.inner.reset(seed)

    def __call__(self, history):
        return self.inner(history)


# Every policy kind make_policy builds. Kinds that own a simulator (a planner's MuJoCo copy, or the backend the BC
# wrapper converts actions with) are rebuilt for each start state by clone_policy; the others create their
# per-episode state (queue, random generator) in reset() and share only read-only network weights.
POLICY_KINDS = ("dp", "bc", "expert", "cem", "chase", "sched", "mpc", "random", "hold")
STATEFUL_KINDS = ("bc", "expert", "cem", "chase", "sched", "mpc")


def _scripted_sources(policy) -> list | None:
    """The classes and modules whose code decides a scripted policy's actions (None for other policies)."""
    import modo_sim.experts as experts

    if isinstance(policy, HeldOutPolicy):
        import modo_sim.policies.heldout as heldout

        return [HeldOutPolicy, heldout]
    if isinstance(policy, ExpertPolicy):
        own = [type(policy)] if type(policy) is not ExpertPolicy else []
        return [ExpertPolicy, *own, experts]
    return None


@functools.lru_cache(maxsize=None)
def _source_digest(objs: tuple) -> str:
    import hashlib
    import inspect

    return hashlib.sha256("\n".join(inspect.getsource(o) for o in objs).encode()).hexdigest()[:12]


def scripted_source_hash(policy) -> str | None:
    """Short hash of the source of a scripted policy's behaviour, or None for checkpoint and simple policies."""
    objs = _scripted_sources(policy)
    return None if objs is None else _source_digest(tuple(objs))


def make_policy(spec: tuple, xml_path: str | Path | None = None) -> Policy:
    """Build a policy from a spec tuple: ``("dp", path)``, ``("bc", path)``, ``("expert", eps)``,
    ``("cem", eps)``, ``("chase", eps)``, ``("sched", kind, eps)``, ``("mpc", samples, horizon)``, ``("random",)``
    or ``("hold",)``. ``sched`` and ``mpc`` are in :mod:`modo_sim.bench.extra_policies`.

    ``xml_path`` is the scene the scripted planners plan on (default: the task's own scene).
    """
    kind = spec[0]
    if kind in ("sched", "mpc"):
        from modo_sim.bench.extra_policies import make_extra_policy

        return make_extra_policy(spec, xml_path)
    if kind in ("cem", "chase"):
        return HeldOutPolicy(kind, spec[1], xml_path)
    if kind == "dp":
        return DiffusionPolicyWrapper(Path(spec[1]))
    if kind == "bc":
        return BCPolicyWrapper(Path(spec[1]))
    if kind == "expert":
        return ExpertPolicy(spec[1], xml_path)
    if kind == "random":
        return RandomPolicy()
    if kind == "hold":
        return HoldPolicy()
    raise ValueError(f"unknown policy kind {kind!r}; known kinds: {', '.join(POLICY_KINDS)}")


def _policy_row(name, gt_cov, wm_cov, gt_max, wm_max, replay_err) -> dict:
    """One policy's result: means over start states plus the per-seed final coverages (for bootstrap CIs)."""
    return {"policy": name, "gt_final_coverage": float(np.mean(gt_cov)), "wm_final_coverage": float(np.mean(wm_cov)),
            "gt_max_coverage": float(np.mean(gt_max)), "wm_max_coverage": float(np.mean(wm_max)),
            "replay_t_err_cm@10/50/100": [float(x) for x in np.mean(replay_err, 0)],
            "gt_final_coverage_per_seed": [float(x) for x in gt_cov],
            "wm_final_coverage_per_seed": [float(x) for x in wm_cov]}


def bootstrap_ci(rows: list[dict], n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict | None:
    """95% intervals for Spearman, MMRV and mean |gap| by resampling start states (the same
    resample for every policy). Returns None if the rows carry no per-seed values."""
    if not rows or any("gt_final_coverage_per_seed" not in r for r in rows):
        return None
    G = np.array([r["gt_final_coverage_per_seed"] for r in rows])
    W = np.array([r["wm_final_coverage_per_seed"] for r in rows])
    rng = np.random.default_rng(seed)
    n = G.shape[1]
    stats = {"spearman": [], "mmrv": [], "mean_abs_gap": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        g, w = G[:, idx].mean(1), W[:, idx].mean(1)
        stats["spearman"].append(spearman(g, w) if np.std(w) > 0 and np.std(g) > 0 else np.nan)
        stats["mmrv"].append(mmrv(g, w))
        stats["mean_abs_gap"].append(float(np.abs(g - w).mean()))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    dropped = {k: int(np.sum(np.isnan(v))) for k, v in stats.items()}  # undefined resamples, left out
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for k, v in stats.items()} | {
        "n_boot": n_boot, "level": level, "n_dropped": dropped}


@torch.no_grad()
def evaluate_policy(spec: tuple, cfg: dict) -> dict:
    """Score one policy over all seeds, in physics and inside the world model."""
    # no_grad as a decorator, not torch.set_grad_enabled(False): run_benchmark() may run in the caller's process
    if cfg.get("single_thread"):
        torch.set_num_threads(1)
    env_id = cfg.get("env_id", "ModoPushT-v0")
    xml = scene_path(env_id)
    wm = load_world_model(cfg["world_model"], env_id=env_id)
    # A planning policy (the scripted expert) plans on its own scene; by default the task's.
    pxml = cfg.get("policy_xml") or xml
    pol = make_policy(spec, pxml)
    if cfg.get("policy_xml") and spec[0] in ("expert", "cem"):  # a different planner scene is a different policy
        pol._fingerprint = f"{pol.name}|planner:{_file_sha256(pxml)[:12]}"
    start = int(cfg.get("start", 0))
    backend = MujocoBackend(xml_path=xml)
    matched, horizon, in_step = cfg["matched"], cfg["horizon"], cfg.get("in_step", False)
    cache = Path(cfg["gt_cache"]) if cfg["gt_cache"] else None
    gt_cov, wm_cov, gt_max, wm_max, replay_err = [], [], [], [], []
    vel_est = None
    if cfg.get("velocity", "diff") == "learned":
        from modo_sim.neural.velocity import LinearVelocityEstimator

        vel_est = LinearVelocityEstimator.load()
    if cfg.get("batch") and getattr(wm, "batched", False):
        seeds = [cfg["first_seed"] + k for k in range(cfg["seeds"])]
        gts = [cached_ground_truth(cache, pol, sd, horizon, wm.context, matched, backend, env_id=env_id,
                                   keep_frames=max(8, start + wm.context)) for sd in seeds]
        pols = [pol] + [clone_policy(spec, pol, pxml) for _ in seeds[1:]]
        targets = [episode_target(env_id, sd) for sd in seeds]
        nf_c, nf_r = [], []
        _, ci = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, matched=matched, vel_est=vel_est,
                                   in_step=in_step, start=start, targets=targets, nonfinite=nf_c)
        poses_r, _ = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, replay=True, matched=matched,
                                        start=start, targets=targets, nonfinite=nf_r)
        n_nonfinite = sum(a or b for a, b in zip(nf_c, nf_r))
        for g, c_im, pr in zip(gts, ci, poses_r):
            s = g[0]
            gt_cov.append(g[4][-1])
            wm_cov.append(c_im[-1])
            gt_max.append(g[4].max())
            wm_max.append(c_im.max())
            err = np.linalg.norm(pr[:, 2:4] - s[start: start + len(pr), 4:6], axis=1) * 100
            replay_err.append([err[min(h, len(err) - 1)] for h in (10, 50, 100)])
        return _with_nonfinite(_policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err), n_nonfinite)
    n_nonfinite = 0
    for k in range(cfg["seeds"]):
        seed = cfg["first_seed"] + k
        s, f, a, d, c = cached_ground_truth(cache, pol, seed, horizon, wm.context, matched, backend, env_id=env_id,
                                            keep_frames=max(8, start + wm.context))
        dl = d if matched else None
        target = episode_target(env_id, seed)
        nf: list = []
        _, ci = run_imagined(pol, wm, s, f, a, seed, horizon, backend, gt_deltas=dl, vel_est=vel_est,
                             in_step=in_step, start=start, target=target, nonfinite=nf)
        poses_r, _ = run_imagined(pol, wm, s, f, a, seed, horizon, backend, replay=True, gt_deltas=dl,
                                  start=start, target=target, nonfinite=nf)
        n_nonfinite += bool(nf)
        gt_cov.append(c[-1])
        wm_cov.append(ci[-1])
        gt_max.append(c.max())
        wm_max.append(ci.max())
        err = np.linalg.norm(poses_r[:, 2:4] - s[start: start + len(poses_r), 4:6], axis=1) * 100
        replay_err.append([err[min(h, len(err) - 1)] for h in (10, 50, 100)])
    return _with_nonfinite(_policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err), n_nonfinite)


def _with_nonfinite(row: dict, n: int) -> dict:
    """Record episodes the world model ended with a non-finite pose (the field is absent when there were none)."""
    if n:
        row["nonfinite_episodes"] = int(n)
    return row


def _print_row(row: dict, t0: float) -> None:
    print(f"{row['policy']:28s} GT cov {row['gt_final_coverage']:.3f}  WM cov {row['wm_final_coverage']:.3f}  "
          f"replay err cm {np.round(row['replay_t_err_cm@10/50/100'], 1)}  ({(time.perf_counter() - t0) / 60:.1f} min)",
          flush=True)


def main() -> None:
    """Command line: ``python benchmarks/fidelity.py --world-model ... --out result.json`` (see ``--help``)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True,
                   help="wm.pt checkpoint, 'oracle', 'oracle-true-velocity', 'oracle-readout', 'frozen', package.module:Class, or frames:package.module:Class (an image model, read with the standard pose reader) "
                        "(see world_model_api.py)")
    p.add_argument("--env-id", default="ModoPushT-v0", help="Task: ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    p.add_argument("--policies", type=Path, nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--bc-policies", type=Path, nargs="*", default=[],
                   help="Behaviour-cloning checkpoints from training/train_bc.py (a third policy family).")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[],
                   help="Add the scripted-expert policy family at these noise levels, e.g. 0 0.25 0.5 0.75.")
    p.add_argument("--cem-eps", type=float, nargs="*", default=[],
                   help="Held-out family: a cross-entropy-method planner (modo_sim.policies.heldout) at these noise "
                        "levels; never in any world model's training data.")
    p.add_argument("--chase-eps", type=float, nargs="*", default=[],
                   help="Held-out family: a reactive chase rule that uses only the current state, at these noise levels.")
    p.add_argument("--no-references", action="store_true", help="Skip the random/hold reference policies.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--split", choices=["dev", "test"], default=None,
                   help="Start states: dev (from 200000, for tuning) or the locked test set (from 900000, for a paper "
                        "run; needs --log-test-use). Without it, --first-seed decides, as before.")
    p.add_argument("--log-test-use", default=None, help="Why the locked test start states are opened (logged).")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("fidelity_results.json"))
    p.add_argument("--protocol", choices=list(PROTOCOLS), default="1.0",
                   help="1.0 (default, Fidelity Protocol 1.0): physics executes the same <=2 cm delta commands the "
                        "world model receives and the policy continues from the physics context without restarting "
                        "(the v0.2 rollouts), with core (anchor-free) metrics in the summary; v0.2: the same rollouts "
                        "without the 1.0 label; matched: legacy protocol v0.1 (the policy restarts when imagination "
                        "begins), kept for stored results; v0: physics executes raw position targets")
    p.add_argument("--workers", type=int, default=1, help="Evaluate this many policies in parallel processes.")
    p.add_argument("--bootstrap", type=int, default=1000,
                   help="Bootstrap resamples of the start states for 95%% intervals in summary['ci95'] (0: off).")
    p.add_argument("--batch", action="store_true",
                   help="Roll out all seeds of a policy together when the world model supports it (batched = True).")
    p.add_argument("--velocity", choices=["diff", "learned"], default="diff",
                   help="How policies inside the world model get velocities: one-step finite difference of the "
                        "predicted poses (diff, default) or modo_sim.neural.velocity.LinearVelocityEstimator (learned).")
    p.add_argument("--gt-cache", type=Path, default=None,
                   help="Directory to cache ground-truth rollouts in, shared across world models.")
    args = p.parse_args()
    from modo_sim.bench.splits import resolve_first_seed

    first_seed = resolve_first_seed(args.split, args.first_seed, args.log_test_use, label=str(args.out))
    result = run_benchmark(args.world_model, policies=args.policies, bc_policies=args.bc_policies,
                           expert_eps=args.expert_eps, references=not args.no_references, seeds=args.seeds,
                           cem_eps=args.cem_eps, chase_eps=args.chase_eps,
                           first_seed=first_seed, horizon=args.horizon, protocol=args.protocol,
                           workers=args.workers, bootstrap=args.bootstrap, batch=args.batch, velocity=args.velocity,
                           gt_cache=args.gt_cache, env_id=args.env_id)
    result["summary"]["first_seed"] = first_seed  # the start states are first_seed .. first_seed + seeds - 1
    if args.split:
        result["summary"]["split"] = args.split
    print(json.dumps(result["summary"], indent=2))
    args.out.write_text(json.dumps(result, indent=2))


# the MuJoCo build the benchmark's ground truth is defined for (pinned in the bench extra of pyproject.toml)
BENCHMARK_MUJOCO = "4.2.0"

# protocol name -> (physics executes matched delta actions, policy kept in step at the hand-over)
# "1.0" (Fidelity Protocol 1.0, the default of the command-line tools) rolls out exactly as "v0.2"; its results
# also carry the core (anchor-free) metrics and protocol_version. "matched" is protocol v0.1, kept frozen as
# legacy so that stored results stay reproducible.
PROTOCOLS = {"v0": (False, False), "matched": (True, False), "v0.2": (True, True), "1.0": (True, True)}
PROTOCOL_VERSION = {"v0": "0.0", "matched": "0.1-legacy", "v0.2": "0.2", "1.0": "1.0"}


def run_benchmark(world_model: str, policies: Sequence[str | Path] = (), bc_policies: Sequence[str | Path] = (),
                  expert_eps: Sequence[float] = (), references: bool = True,
                  cem_eps: Sequence[float] = (), chase_eps: Sequence[float] = (),
                  extra_specs: Sequence[tuple] = (),
                  seeds: int = 30, first_seed: int = 200_000, horizon: int = 150, protocol: str = "1.0",
                  workers: int = 1, bootstrap: int = 1000, batch: bool = False, velocity: str = "diff",
                  gt_cache: Path | str | None = None, env_id: str = "ModoPushT-v0",
                  start: int = 0, policy_xml: str | None = None) -> dict:
    """Run the Fidelity Benchmark and return ``{"summary": ..., "policies": [...]}`` (what ``--out`` writes).

    ``world_model`` is a ``wm.pt`` path, ``"oracle"``, ``"oracle-true-velocity"``, ``"frozen"`` or
    ``package.module:Class``. ``policies`` and ``bc_policies`` are checkpoint paths; ``expert_eps``,
    ``cem_eps`` and ``chase_eps`` are noise levels in [0, 1] for the scripted policies; ``extra_specs`` are further
    ``make_policy`` spec tuples (for example ``("sched", "ramp", 1.0)`` or ``("mpc", 64, 16)``); ``references`` adds
    ``random`` and ``hold``. Every policy runs from start states ``first_seed`` .. ``first_seed + seeds - 1``
    for ``horizon`` steps of 20 ms. ``protocol`` is ``"1.0"``, ``"v0.2"``, ``"matched"`` (v0.1) or ``"v0"``;
    ``start`` hands over to the world model that many steps into the episode. ``bootstrap`` is the number
    of start-state resamples for the 95% intervals (0 = none). Coverage values in the result are in [0, 1].
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, got {protocol!r}")
    matched, in_step = PROTOCOLS[protocol]
    specs: list[tuple] = [("dp", str(ck)) for ck in policies]
    specs += [("bc", str(ck)) for ck in bc_policies]
    specs += [("expert", e) for e in expert_eps]
    specs += [("cem", e) for e in cem_eps] + [("chase", e) for e in chase_eps]
    specs += [tuple(x) for x in extra_specs]
    if references:
        specs += [("random",), ("hold",)]
    cfg = {"world_model": world_model, "seeds": seeds, "first_seed": first_seed,
           "horizon": horizon, "matched": matched, "in_step": in_step, "gt_cache": str(gt_cache) if gt_cache else None,
           "single_thread": workers > 1, "env_id": env_id, "batch": batch,
           "velocity": velocity, "start": int(start), "policy_xml": policy_xml}

    t0 = time.perf_counter()
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            jobs = [pool.apply_async(evaluate_policy, (spec, cfg)) for spec in specs]
            rows = []
            for job in jobs:
                rows.append(job.get())
                _print_row(rows[-1], t0)
    else:
        rows = []
        for spec in specs:
            rows.append(evaluate_policy(spec, cfg))
            _print_row(rows[-1], t0)
    wm_name = load_world_model(world_model, env_id=env_id).name

    gt = np.array([r["gt_final_coverage"] for r in rows])
    im = np.array([r["wm_final_coverage"] for r in rows])
    summary = {
        "world_model": wm_name + ("+learned_velocity" if velocity == "learned" else ""), "env_id": env_id,
        "protocol": protocol, "n_policies": len(rows), "seeds": seeds, "horizon": horizon,
        **({"start": int(start)} if start else {}),
        **({"policy_xml": str(policy_xml)} if policy_xml else {}),
        "spearman": spearman(gt, im), "pearson": pearson(gt, im),
        "mean_abs_gap": float(np.abs(gt - im).mean()), "mmrv": mmrv(gt, im),
        "kendall_tau_b": kendall_tau_b(gt, im), "pairwise_agreement": pairwise_agreement(gt, im),
        "pairwise_agreement_tol0.02": pairwise_agreement(gt, im, 0.02),
        "metrics_version": "v0.8.1: Spearman and Kendall tie-aware; MMRV tie rule as documented in mmrv()",
        "protocol_version": PROTOCOL_VERSION[protocol],
        "core": {k: v for k, v in core_metrics(rows).items()},
        "command": " ".join(sys.argv),
    }
    n_nonfinite = sum(r.get("nonfinite_episodes", 0) for r in rows)
    if n_nonfinite:  # absent when every rollout stayed finite, so such result files are unchanged
        summary["n_nonfinite_episodes"] = int(n_nonfinite)
        print(f"warning: the world model returned non-finite poses in {n_nonfinite} episodes; "
              "they are scored as fails", flush=True)
    try:
        from importlib.metadata import version

        summary["modo_version"] = version("modo-sim")
    except Exception:  # running from a source tree that is not installed
        summary["modo_version"] = "unknown"
    summary["git_commit"] = _git_commit()
    # Physics can differ in the last digits between MuJoCo builds, enough to flip a contact-rich
    # episode, so record the versions that produced the ground truth.
    summary["mujoco_version"] = mujoco.__version__
    summary["mujoco_matches_benchmark"] = mujoco.__version__ == BENCHMARK_MUJOCO
    if mujoco.__version__ != BENCHMARK_MUJOCO:
        print(f"warning: MuJoCo {mujoco.__version__} is not the benchmark's pinned {BENCHMARK_MUJOCO} "
              "(pip install 'modo-sim[bench]'); physics outcomes can differ between builds", flush=True)
    summary["torch_version"] = torch.__version__
    try:
        import hashlib

        summary["world_model_sha256"] = hashlib.sha256(Path(world_model).read_bytes()).hexdigest()
    except (OSError, TypeError):  # "oracle", "frozen" or a package.module:Class
        summary["world_model_sha256"] = None
    ci = bootstrap_ci(rows, bootstrap) if bootstrap > 0 else None
    if ci is not None:
        summary["ci95"] = ci
    from modo_sim.bench.verdicts import verdicts_from_rows

    v = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", SUCCESS_COVERAGE)
    if v is not None:
        summary["verdicts"] = v
    return {"summary": summary, "policies": rows}


if __name__ == "__main__":
    main()
