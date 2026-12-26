# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Benchmark rollouts: physics ground truth, imagined rollouts (single and batched) and the hand-over.

Moved out of ``modo_sim/bench/fidelity.py`` without changes; every name is still importable from there.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import mujoco
import numpy as np
import torch

import modo_sim  # noqa: F401  (registers the tasks)
from modo_sim.bench.policies import Policy, _file_sha256, to_delta
from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.env import scene_path
from modo_sim.neural.world_model import pose_to_state
from modo_sim.physics.mujoco_backend import MujocoBackend

if TYPE_CHECKING:
    from modo_sim.neural.velocity import LinearVelocityEstimator

# One physics episode: states (T+1, 11) in metres and m/s, frames (F, H, W, 3) uint8 (all T+1 frames, or the
# first ``keep_frames`` when cached), position actions (T, 2) in [-1, 1] of the workspace, executed delta
# actions (T, 2) in [-1, 1] (1.0 = 2 cm), coverage after each step (T+1,) in [0, 1].
GroundTruth = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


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
        if hasattr(policy, "set_target"):   # learned goal-conditioned policies (kind "gbc")
            policy.set_target(target)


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
                     backend: MujocoBackend | None = None, env_id: str = "ModoPushT-v0",
                     n_frames: int | None = None) -> GroundTruth:
    """Run a policy in MuJoCo from ``seed`` for ``horizon`` steps.

    ``matched=True`` (Fidelity v0.1, default): every position action is executed as the
    delta action a world model receives (a move of at most 2 cm per 20 ms step towards
    the target), so physics and imagination execute exactly the same commands.
    ``matched=False`` (v0): position actions are executed directly; about a fifth of a
    Diffusion Policy's targets are more than 2 cm away and cannot be expressed as one
    delta action, which inflates every world model's error.

    Returns states (T+1, 11), frames (T+1, H, W, 3), position actions (T, 2),
    executed delta actions (T, 2) and coverage (T+1,).

    ``n_frames`` renders only the first ``n_frames`` frames (a world model sees only its context frames).
    Rendering is most of a physics rollout's cost and does not touch the simulation, so states, actions and
    coverage are the same as with every frame rendered.
    """
    backend = backend or MujocoBackend()
    mode = "delta" if matched else "position"
    # Unwrapped: keep stepping after success so every policy is scored at the same horizon.
    env = gym.make(env_id, obs_mode="rgb_state", action_mode=mode).unwrapped
    obs, info = env.reset(seed=seed)
    reset_policy(policy, seed, episode_target(env_id, seed))
    states, frames, pos_actions, deltas, covs = [obs["state"]], [obs["rgb"]], [], [], [info["coverage"]]
    for t in range(horizon):
        if n_frames is not None and len(frames) >= n_frames:
            env.obs_mode = "state"  # stop rendering; the state vector is built the same way
        a = policy(states)
        d = to_delta(a, states[-1][:2], backend)
        obs, _, terminated, _, info = env.step(d if matched else a)
        pos_actions.append(a)
        deltas.append(d)
        states.append(obs["state"])
        if "rgb" in obs:
            frames.append(obs["rgb"])
        covs.append(info["coverage"])
    env.close()
    return np.array(states), np.array(frames), np.array(pos_actions), np.array(deltas), np.array(covs)


def _check_frames(frames, need: int) -> None:
    if len(frames) < need:
        raise ValueError(f"ground truth kept {len(frames)} frames but the hand-over needs {need}; "
                         "use a fresh --gt-cache for a later start")


def _ground_truth_key(policy: Policy, env_id: str) -> str:
    """Short hash of everything a physics rollout depends on besides seed, horizon and protocol.

    Policy checkpoint content, the scene file, and the modo-sim and MuJoCo versions. A new
    checkpoint saved under an old file name, an edited scene or an upgrade gives a new cache entry.
    """
    import hashlib

    from modo_sim import __version__

    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    scene = scene_path(env_id) or DEFAULT_SCENE_PATH
    if env_id == "ModoArmPushT-v0":  # its class picks the arm scene; the registered spec names no scene file
        from modo_sim.physics.mujoco_backend import ARM_PUSH_T_SCENE_PATH

        scene = ARM_PUSH_T_SCENE_PATH
    parts = [policy.fingerprint, _file_sha256(scene), __version__, mujoco.__version__]
    if env_id in GOAL_ENVS:  # rollouts made before the planners followed the drawn target must not be reused
        parts.append("episode-target")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def cached_ground_truth(cache_dir: Path | None, policy: Policy, seed: int, horizon: int, context: int,
                        matched: bool, backend: MujocoBackend, keep_frames: int = 8,
                        env_id: str = "ModoPushT-v0") -> GroundTruth:
    """``run_ground_truth`` with an on-disk cache (ground truth does not depend on the world model).

    An entry stores the first ``max(keep_frames, context)`` rendered frames. If a later run needs more frames
    than an entry holds (a longer context or a later hand-over), the rollout is run again to render them; its
    states must equal the stored ones exactly (otherwise a ValueError), and the entry is rewritten with the
    extra frames. States, actions and coverage never change.
    """
    path = None
    keep = max(keep_frames, context)  # world models only see the context frames
    stored = None
    if cache_dir is not None:
        task = "" if env_id == "ModoPushT-v0" else f"{env_id}__"
        key = _ground_truth_key(policy, env_id)
        path = cache_dir / f"{task}{policy.name}__s{seed}_h{horizon}_{'matched' if matched else 'v0'}_{key}.npz"
        if path.exists():
            z = np.load(path)
            stored = (z["states"], z["frames"], z["pos_actions"], z["deltas"], z["covs"])
            if len(stored[1]) >= min(keep, horizon + 1):
                return stored
    s, f, a, d, c = run_ground_truth(policy, seed, horizon, context, matched, backend, env_id, n_frames=keep)
    f = f[:keep]
    if stored is not None and not (np.array_equal(stored[0], s) and np.array_equal(stored[4], c)):
        raise ValueError(f"{path} holds a rollout that differs from a fresh one; the cache is stale or the "
                         "policy is not deterministic - use a fresh --gt-cache")
    if path is not None:
        import os
        import tempfile

        cache_dir.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and rename it, so a process reading the cache in parallel (workers, or
        # several runs sharing --gt-cache) never sees a half-written file.
        fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".npz.tmp")
        os.close(fd)
        try:
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, states=s, frames=f, pos_actions=a, deltas=d, covs=c)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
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
        elif getattr(wm, "predicts_velocity", False):
            hist_states.append(_with_velocity(np.stack(poses[-2:]), wm.velocity(), backend))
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
        V = np.asarray(wm.velocity_batch(), np.float32) if getattr(wm, "predicts_velocity", False) else None
        for b in range(B):
            p = P[b]
            if dead[b] or not _all_finite(p):
                dead[b] = True
                poses[b].append(poses[b][-1])
                covs[b].append(0.0)
                continue
            poses[b].append(p)
            exe[b].append(np.asarray(acts[b], np.float32))
            if V is not None:
                hist[b].append(_with_velocity(np.stack(poses[b][-2:]), V[b], backend))
            elif vel_est is not None:
                hist[b].append(vel_est.state(np.stack(poses[b]), np.stack(exe[b])))
            else:
                hist[b].append(pose_to_state(np.stack(poses[b][-2:]), backend.dt * 10)[-1])
            covs[b].append(coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4])), targets[b]))
    if nonfinite is not None:
        nonfinite.extend(dead)
    return [np.array(p) for p in poses], [np.array(c) for c in covs]


def _with_velocity(last_poses: np.ndarray, velocity: np.ndarray, backend) -> np.ndarray:
    """11-D state of the newest pose with the world model's own predicted velocities (``predicts_velocity``)."""
    s = pose_to_state(last_poses, backend.dt * 10)[-1].copy()
    s[[2, 3, 8, 9, 10]] = np.asarray(velocity, np.float32)
    return s


def _all_finite(poses) -> bool:
    return bool(np.all(np.isfinite(np.asarray(poses, np.float64))))


def _finite_fill(poses) -> list:
    """Replace non-finite context poses so a dead episode can still be held (it is scored 0 anyway)."""
    return [np.where(np.isfinite(p), p, 0.0).astype(np.float32) for p in poses]


# the MuJoCo build the benchmark's ground truth is defined for (pinned in the bench extra of pyproject.toml)
BENCHMARK_MUJOCO = "4.2.0"

# protocol name -> (physics executes matched delta actions, policy kept in step at the hand-over)
# "1.0" (Fidelity Protocol 1.0, the default of the command-line tools) rolls out exactly as "v0.2"; its results
# also carry the core (anchor-free) metrics and protocol_version. "matched" is protocol v0.1, kept frozen as
# legacy so that stored results stay reproducible.
PROTOCOLS = {"v0": (False, False), "matched": (True, False), "v0.2": (True, True), "1.0": (True, True)}
PROTOCOL_VERSION = {"v0": "0.0", "matched": "0.1-legacy", "v0.2": "0.2", "1.0": "1.0"}

