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
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch

import modo_sim  # noqa: F401
from modo_sim.neural.world_model import pose_to_state
from modo_sim.env import scene_path
from modo_sim.physics.mujoco_backend import WORKSPACE_LIMIT, MujocoBackend

from modo_sim.bench.world_model_api import WorldModelAPI, load_world_model


# ----------------------------------------------------------------------------- policies


class Policy:
    """Position-action policy acting on a history of 11-D states."""

    name = "policy"

    @property
    def fingerprint(self) -> str:
        """What makes this policy's actions unique; part of the ground-truth cache key."""
        return getattr(self, "_fingerprint", self.name)

    def reset(self, seed: int) -> None:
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

        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        self.chunk, self.execute = int(ck.get("chunk", 1)), int(ck.get("execute", 1))
        self.model = MLPPolicy(sd["obs_mean"].shape[0], 2 * self.chunk)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()

    def reset(self, seed):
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

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, history):
        cur = history[-1][:2] / WORKSPACE_LIMIT
        return np.clip(cur + self.rng.uniform(-0.06, 0.06, 2), -1, 1).astype(np.float32)


class HoldPolicy(Policy):
    name = "hold"

    def reset(self, seed):
        pass

    def __call__(self, history):
        return np.clip(history[-1][:2] / 0.315, -1, 1).astype(np.float32)


class ExpertPolicy(Policy):
    """The scripted ModoPushT expert as a second policy family, made worse by epsilon noise.

    It observes only the state history it is given (inside a world model: the probed
    state) and plans on its own MuJoCo copy synced to that state. With probability
    ``eps`` each step's action is replaced by a uniform random delta action, which gives
    a family of policies of graded quality that does not come from imitation learning.
    """

    def __init__(self, eps: float, xml_path=None) -> None:
        from modo_sim.experts import PushTExpert

        self.eps = float(eps)
        self.name = f"expert_eps{self.eps:g}"
        self.b = MujocoBackend(xml_path=xml_path)
        self.expert = PushTExpert(self.b)

    def reset(self, seed):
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


def run_ground_truth(policy: Policy, seed: int, horizon: int, context: int, matched: bool = True,
                     backend: MujocoBackend | None = None, env_id: str = "ModoPushT-v0"):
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
    policy.reset(seed)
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
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def cached_ground_truth(cache_dir: Path | None, policy: Policy, seed: int, horizon: int, context: int,
                        matched: bool, backend: MujocoBackend, keep_frames: int = 8, env_id: str = "ModoPushT-v0"):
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
def run_imagined(policy: Policy, wm: WorldModelAPI, gt_states, gt_frames, gt_pos_actions, seed: int,
                 horizon: int, backend: MujocoBackend, replay: bool = False, gt_deltas=None, vel_est=None,
                 in_step: bool = False, start: int = 0):
    """Closed-loop (or replayed) rollout inside a world model, scored from its poses.

    With ``gt_deltas`` (matched protocol) the context and replayed actions are exactly the
    delta actions MuJoCo executed.

    ``in_step=False`` (protocol v0.1): the policy is reset when imagination starts, so action
    chunks, noise and planner memory restart while physics kept them. ``in_step=True``
    (protocol v0.2): the policy is fed the context states it saw in physics, so it continues
    exactly where the physics episode was.

    ``start`` > 0 hands over to the world model ``start`` steps into the physics episode, so its
    context frames can already show the block moving (``start=0`` is the standard benchmark).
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
    policy.reset(seed)
    if (in_step or S0 > 0) and not replay:
        for t in range(S0 + K - 1):  # the calls the policy made in physics before the hand-over
            policy(list(gt_states[:t + 1]))
    hist_states = list(gt_states[:S0 + K])
    acts = [np.asarray(x, np.float32) for x in a_ctx]
    covs = []
    for t in range(S0 + K - 1, horizon):
        if replay:
            pos_a = gt_pos_actions[t]
        else:
            if t == S0 + K - 1 and not in_step:  # v0.1: the policy restarts here
                policy.reset(seed)
            pos_a = policy(hist_states)
        if replay and gt_deltas is not None:
            a = gt_deltas[t]
        else:
            a = to_delta(pos_a, poses[-1][:2], backend)
        p = np.asarray(wm.step(a), np.float32)
        poses.append(p)
        acts.append(np.asarray(a, np.float32))
        if getattr(wm, "true_velocity", False):
            hist_states.append(wm.full_state())
        elif vel_est is not None:
            hist_states.append(vel_est.state(np.stack(poses), np.stack(acts)))
        else:
            hist_states.append(pose_to_state(np.stack(poses[-2:]), backend.dt * 10)[-1])
        yaw = float(np.arctan2(p[5], p[4]))
        covs.append(backend.coverage_from_pose(p[2:4], yaw)[0])
    return np.array(poses), np.array(covs)


@torch.no_grad()
def run_imagined_batch(policies: list, wm: WorldModelAPI, gts: list, seeds: list, horizon: int,
                       backend: MujocoBackend, replay: bool = False, matched: bool = True, vel_est=None,
                       in_step: bool = False, start: int = 0):
    """``run_imagined`` for several seeds at once through ``wm.reset_batch`` / ``wm.step_batch``.

    ``policies`` holds one independent policy object per seed; ``gts`` the per-seed ground truth
    ``(states, frames, pos_actions, deltas, covs)``. Each episode sees exactly the inputs it would
    see alone; only the world model's computation is batched.
    """
    K, B, S0 = wm.context, len(seeds), start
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
    hist = [list(S[b][:S0 + K]) for b in range(B)]
    exe = [list(a_ctx[b]) for b in range(B)]
    covs = [[] for _ in range(B)]
    for b, (pol, seed) in enumerate(zip(policies, seeds)):
        pol.reset(seed)
        if (in_step or S0 > 0) and not replay:
            for t in range(S0 + K - 1):
                pol(list(S[b][:t + 1]))
    for t in range(S0 + K - 1, horizon):
        acts = []
        for b in range(B):
            if replay:
                pos_a = A[b][t]
            else:
                if t == S0 + K - 1 and not in_step:
                    policies[b].reset(seeds[b])
                pos_a = policies[b](hist[b])
            acts.append(Dl[b][t] if (replay and matched) else to_delta(pos_a, poses[b][-1][:2], backend))
        P = np.asarray(wm.step_batch(np.asarray(acts, np.float32)), np.float32)
        for b in range(B):
            p = P[b]
            poses[b].append(p)
            exe[b].append(np.asarray(acts[b], np.float32))
            if vel_est is not None:
                hist[b].append(vel_est.state(np.stack(poses[b]), np.stack(exe[b])))
            else:
                hist[b].append(pose_to_state(np.stack(poses[b][-2:]), backend.dt * 10)[-1])
            covs[b].append(backend.coverage_from_pose(p[2:4], float(np.arctan2(p[5], p[4])))[0])
    return [np.array(p) for p in poses], [np.array(c) for c in covs]


def clone_policy(spec: tuple, pol: Policy, xml_path=None) -> Policy:
    """An independent policy object for another seed (the scripted expert owns a simulator)."""
    import copy

    return make_policy(spec, xml_path) if spec[0] == "expert" else copy.copy(pol)


# ----------------------------------------------------------------------------- metrics


def _average_ranks(x) -> np.ndarray:
    """Ranks with ties given their average rank (as scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        tied = x == v
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(x, y) -> float:
    """Spearman rank correlation with tied values given average ranks; NaN if either side is constant."""
    rx, ry = _average_ranks(x), _average_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y) -> float:
    """Pearson correlation; NaN (without a NumPy warning) if either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def kendall_tau_b(x, y) -> float:
    """Kendall's tau-b (tie-corrected, as scipy.stats.kendalltau); NaN if either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = np.sqrt((conc + disc + tx) * (conc + disc + ty))
    return float((conc - disc) / denom) if denom > 0 else float("nan")


def auroc(score, label) -> float:
    """Area under the ROC curve for ``score`` separating ``label`` True from False, ties counted as half
    (the Mann-Whitney statistic, as sklearn.metrics.roc_auc_score). NaN if either class is empty."""
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(score) + 1
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pairwise_agreement(true, pred, tol: float = 0.0) -> float:
    """Share of policy pairs that the prediction orders like the truth.

    Pairs whose true scores differ by ``tol`` or less are treated as ties and left out, so near-tied policies
    (which even physics cannot order reliably) do not count either way. NaN if no pair is left.
    """
    true, pred = np.asarray(true, dtype=float), np.asarray(pred, dtype=float)
    ok = total = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            if abs(true[i] - true[j]) <= tol:
                continue
            total += 1
            ok += np.sign(pred[i] - pred[j]) == np.sign(true[i] - true[j])
    return float(ok / total) if total else float("nan")


def mmrv(true, pred) -> float:
    """Mean maximum rank violation (as in SIMPLER, Li et al. 2024).

    Ties: two policies with equal true scores never form a violation (their gap is 0). Two policies whose
    predicted scores are equal but whose true scores differ count as a violation for the truly worse one: the
    model failed to separate them. This is why the frozen world, which scores every policy the same, gets a
    large MMRV. The rule is unchanged since protocol v0.1, so stored MMRV values stay comparable.
    """
    n = len(true)
    worst = []
    for i in range(n):
        v = [abs(true[i] - true[j]) for j in range(n) if (pred[i] < pred[j]) != (true[i] < true[j])]
        worst.append(max(v) if v else 0.0)
    return float(np.mean(worst))


def _git_commit() -> str:
    """The modo-sim commit the result came from, if the code runs from a git checkout."""
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def make_policy(spec: tuple, xml_path=None) -> Policy:
    kind = spec[0]
    if kind == "dp":
        return DiffusionPolicyWrapper(Path(spec[1]))
    if kind == "bc":
        return BCPolicyWrapper(Path(spec[1]))
    if kind == "expert":
        return ExpertPolicy(spec[1], xml_path)
    return RandomPolicy() if kind == "random" else HoldPolicy()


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
    if cfg.get("policy_xml") and spec[0] == "expert":  # a different planner scene is a different policy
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
        _, ci = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, matched=matched, vel_est=vel_est,
                                   in_step=in_step, start=start)
        poses_r, _ = run_imagined_batch(pols, wm, gts, seeds, horizon, backend, replay=True, matched=matched,
                                        start=start)
        for g, c_im, pr in zip(gts, ci, poses_r):
            s = g[0]
            gt_cov.append(g[4][-1])
            wm_cov.append(c_im[-1])
            gt_max.append(g[4].max())
            wm_max.append(c_im.max())
            err = np.linalg.norm(pr[:, 2:4] - s[start: start + len(pr), 4:6], axis=1) * 100
            replay_err.append([err[min(h, len(err) - 1)] for h in (10, 50, 100)])
        return _policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err)
    for k in range(cfg["seeds"]):
        seed = cfg["first_seed"] + k
        s, f, a, d, c = cached_ground_truth(cache, pol, seed, horizon, wm.context, matched, backend, env_id=env_id,
                                            keep_frames=max(8, start + wm.context))
        dl = d if matched else None
        _, ci = run_imagined(pol, wm, s, f, a, seed, horizon, backend, gt_deltas=dl, vel_est=vel_est,
                             in_step=in_step, start=start)
        poses_r, _ = run_imagined(pol, wm, s, f, a, seed, horizon, backend, replay=True, gt_deltas=dl,
                                  start=start)
        gt_cov.append(c[-1])
        wm_cov.append(ci[-1])
        gt_max.append(c.max())
        wm_max.append(ci.max())
        err = np.linalg.norm(poses_r[:, 2:4] - s[start: start + len(poses_r), 4:6], axis=1) * 100
        replay_err.append([err[min(h, len(err) - 1)] for h in (10, 50, 100)])
    return _policy_row(pol.name, gt_cov, wm_cov, gt_max, wm_max, replay_err)


def _print_row(row: dict, t0: float) -> None:
    print(f"{row['policy']:28s} GT cov {row['gt_final_coverage']:.3f}  WM cov {row['wm_final_coverage']:.3f}  "
          f"replay err cm {np.round(row['replay_t_err_cm@10/50/100'], 1)}  ({(time.perf_counter() - t0) / 60:.1f} min)",
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True,
                   help="wm.pt checkpoint, 'oracle', 'oracle-true-velocity', 'frozen', or package.module:Class "
                        "(see world_model_api.py)")
    p.add_argument("--env-id", default="ModoPushT-v0", help="Task: ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    p.add_argument("--policies", type=Path, nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--bc-policies", type=Path, nargs="*", default=[],
                   help="Behaviour-cloning checkpoints from training/train_bc.py (a third policy family).")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[],
                   help="Add the scripted-expert policy family at these noise levels, e.g. 0 0.25 0.5 0.75.")
    p.add_argument("--no-references", action="store_true", help="Skip the random/hold reference policies.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("fidelity_results.json"))
    p.add_argument("--protocol", choices=list(PROTOCOLS), default="matched",
                   help="matched (v0.1, default): physics executes the same <=2 cm delta commands the world model "
                        "receives, but the policy restarts when imagination begins; v0.2: as matched, and the policy "
                        "continues from the physics context without restarting; v0: physics executes raw position "
                        "targets (results in research/results/*_v0_* files)")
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
    result = run_benchmark(args.world_model, policies=args.policies, bc_policies=args.bc_policies,
                           expert_eps=args.expert_eps, references=not args.no_references, seeds=args.seeds,
                           first_seed=args.first_seed, horizon=args.horizon, protocol=args.protocol,
                           workers=args.workers, bootstrap=args.bootstrap, batch=args.batch, velocity=args.velocity,
                           gt_cache=args.gt_cache, env_id=args.env_id)
    print(json.dumps(result["summary"], indent=2))
    args.out.write_text(json.dumps(result, indent=2))


# an episode passes when its final coverage reaches the environment's success threshold
SUCCESS_COVERAGE = 0.95

# protocol name -> (physics executes matched delta actions, policy kept in step at the hand-over)
PROTOCOLS = {"v0": (False, False), "matched": (True, False), "v0.2": (True, True)}


def run_benchmark(world_model: str, policies=(), bc_policies=(), expert_eps=(), references: bool = True,
                  seeds: int = 30, first_seed: int = 200_000, horizon: int = 150, protocol: str = "matched",
                  workers: int = 1, bootstrap: int = 1000, batch: bool = False, velocity: str = "diff",
                  gt_cache: Path | str | None = None, env_id: str = "ModoPushT-v0",
                  start: int = 0, policy_xml: str | None = None) -> dict:
    """Run the Fidelity Benchmark and return ``{"summary": ..., "policies": [...]}`` (what ``--out`` writes)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, got {protocol!r}")
    matched, in_step = PROTOCOLS[protocol]
    specs: list[tuple] = [("dp", str(ck)) for ck in policies]
    specs += [("bc", str(ck)) for ck in bc_policies]
    specs += [("expert", e) for e in expert_eps]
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
        "command": " ".join(sys.argv),
    }
    try:
        from importlib.metadata import version

        summary["modo_version"] = version("modo-sim")
    except Exception:  # running from a source tree that is not installed
        summary["modo_version"] = "unknown"
    summary["git_commit"] = _git_commit()
    # Physics can differ in the last digits between MuJoCo builds, enough to flip a contact-rich
    # episode, so record the versions that produced the ground truth.
    summary["mujoco_version"] = mujoco.__version__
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
