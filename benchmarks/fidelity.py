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
and true policy scores, mean absolute gap, and MMRV (the fraction of policy pairs the
world model orders wrongly, weighted by how far apart they truly are).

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
import numpy as np
import torch

import modo_sim  # noqa: F401
from modo_sim.neural.world_model import pose_to_state
from modo_sim.physics.mujoco_backend import MujocoBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_model_api import WorldModelAPI, load_world_model  # noqa: E402


# ----------------------------------------------------------------------------- policies


class Policy:
    """Position-action policy acting on a history of 11-D states."""

    name = "policy"

    def reset(self, seed: int) -> None:
        self.queue: list[np.ndarray] = []

    def __call__(self, history: list[np.ndarray]) -> np.ndarray:  # returns position action
        raise NotImplementedError


class DiffusionPolicyWrapper(Policy):
    def __init__(self, path: Path) -> None:
        from train_diffusion import DDPM, load_policy

        self.name = path.stem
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


class RandomPolicy(Policy):
    name = "random"

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, history):
        cur = history[-1][:2] / 0.315
        return np.clip(cur + self.rng.uniform(-0.06, 0.06, 2), -1, 1).astype(np.float32)


class HoldPolicy(Policy):
    name = "hold"

    def reset(self, seed):
        pass

    def __call__(self, history):
        return np.clip(history[-1][:2] / 0.315, -1, 1).astype(np.float32)


# ----------------------------------------------------------------------------- rollouts


def to_delta(pos_action: np.ndarray, pusher_xy: np.ndarray, backend: MujocoBackend) -> np.ndarray:
    """Position action -> the delta action that commands the same target (as far as it can)."""
    target = pos_action * backend.workspace_limit
    return np.clip((target - pusher_xy) / backend.action_scale, -1, 1).astype(np.float32)


def run_ground_truth(policy: Policy, seed: int, horizon: int, context: int, matched: bool = True,
                     backend: MujocoBackend | None = None):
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
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state", action_mode=mode).unwrapped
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


def cached_ground_truth(cache_dir: Path | None, policy: Policy, seed: int, horizon: int, context: int,
                        matched: bool, backend: MujocoBackend, keep_frames: int = 8):
    """``run_ground_truth`` with an on-disk cache (ground truth does not depend on the world model)."""
    path = None
    if cache_dir is not None:
        path = cache_dir / f"{policy.name}__s{seed}_h{horizon}_{'matched' if matched else 'v0'}.npz"
        if path.exists():
            z = np.load(path)
            return z["states"], z["frames"], z["pos_actions"], z["deltas"], z["covs"]
    s, f, a, d, c = run_ground_truth(policy, seed, horizon, context, matched, backend)
    f = f[:max(keep_frames, context)]  # world models only see the context frames
    if path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, states=s, frames=f, pos_actions=a, deltas=d, covs=c)
    return s, f, a, d, c


@torch.no_grad()
def run_imagined(policy: Policy, wm: WorldModelAPI, gt_states, gt_frames, gt_pos_actions, seed: int,
                 horizon: int, backend: MujocoBackend, replay: bool = False, gt_deltas=None):
    """Closed-loop (or replayed) rollout inside a world model, scored from its poses.

    With ``gt_deltas`` (matched protocol) the context and replayed actions are exactly the
    delta actions MuJoCo executed.
    """
    K = wm.context
    # The first K-1 steps happen in reality (the context); their actions are known.
    if gt_deltas is not None:
        a_ctx = np.asarray(gt_deltas[:K - 1], np.float32).reshape(K - 1, 2)
    else:
        a_ctx = np.array([to_delta(gt_pos_actions[t], gt_states[t][:2], backend) for t in range(K - 1)],
                         np.float32).reshape(K - 1, 2)
    poses = list(wm.reset(gt_frames[:K], a_ctx, gt_states[:K] if wm.privileged else None))
    policy.reset(seed)
    hist_states = list(gt_states[:K])
    covs = []
    for t in range(K - 1, horizon):
        if replay:
            pos_a = gt_pos_actions[t]
        else:
            if t == K - 1:  # warm the policy queue on the real context
                policy.reset(seed)
            pos_a = policy(hist_states)
        if replay and gt_deltas is not None:
            a = gt_deltas[t]
        else:
            a = to_delta(pos_a, poses[-1][:2], backend)
        p = np.asarray(wm.step(a), np.float32)
        poses.append(p)
        hist_states.append(pose_to_state(np.stack(poses[-2:]), backend.dt * 10)[-1])
        yaw = float(np.arctan2(p[5], p[4]))
        covs.append(backend.coverage_from_pose(p[2:4], yaw)[0])
    return np.array(poses), np.array(covs)


# ----------------------------------------------------------------------------- metrics


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def mmrv(true, pred) -> float:
    """Mean maximum rank violation (as in SIMPLER, Li et al. 2024)."""
    n = len(true)
    worst = []
    for i in range(n):
        v = [abs(true[i] - true[j]) for j in range(n) if (pred[i] < pred[j]) != (true[i] < true[j])]
        worst.append(max(v) if v else 0.0)
    return float(np.mean(worst))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True,
                   help="wm.pt checkpoint, 'oracle', 'frozen', or package.module:Class (see world_model_api.py)")
    p.add_argument("--policies", type=Path, nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--no-references", action="store_true", help="Skip the random/hold reference policies.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("fidelity_results.json"))
    p.add_argument("--protocol", choices=["matched", "v0"], default="matched",
                   help="matched (v0.1, default): physics executes the same <=2 cm delta commands the world model "
                        "receives; v0: physics executes raw position targets (results in results/*_v0_* files)")
    p.add_argument("--gt-cache", type=Path, default=None,
                   help="Directory to cache ground-truth rollouts in, shared across world models.")
    args = p.parse_args()
    matched = args.protocol == "matched"

    torch.set_grad_enabled(False)
    wm = load_world_model(args.world_model)
    backend = MujocoBackend()
    policies: list[Policy] = [DiffusionPolicyWrapper(ck) for ck in args.policies]
    if not args.no_references:
        policies += [RandomPolicy(), HoldPolicy()]

    rows = []
    t0 = time.perf_counter()
    for pol in policies:
        gt_cov, wm_cov, gt_max, wm_max, replay_err = [], [], [], [], []
        for k in range(args.seeds):
            seed = args.first_seed + k
            s, f, a, d, c = cached_ground_truth(args.gt_cache, pol, seed, args.horizon, wm.context, matched, backend)
            dl = d if matched else None
            _, ci = run_imagined(pol, wm, s, f, a, seed, args.horizon, backend, gt_deltas=dl)
            poses_r, _ = run_imagined(pol, wm, s, f, a, seed, args.horizon, backend, replay=True, gt_deltas=dl)
            gt_cov.append(c[-1])
            wm_cov.append(ci[-1])
            gt_max.append(c.max())
            wm_max.append(ci.max())
            err = np.linalg.norm(poses_r[:, 2:4] - s[: len(poses_r), 4:6], axis=1) * 100
            replay_err.append([err[min(h, len(err) - 1)] for h in (10, 50, 100)])
        row = {"policy": pol.name, "gt_final_coverage": float(np.mean(gt_cov)), "wm_final_coverage": float(np.mean(wm_cov)),
               "gt_max_coverage": float(np.mean(gt_max)), "wm_max_coverage": float(np.mean(wm_max)),
               "replay_t_err_cm@10/50/100": [float(x) for x in np.mean(replay_err, 0)]}
        rows.append(row)
        print(f"{pol.name:28s} GT cov {row['gt_final_coverage']:.3f}  WM cov {row['wm_final_coverage']:.3f}  "
              f"replay err cm {np.round(row['replay_t_err_cm@10/50/100'], 1)}  ({(time.perf_counter() - t0) / 60:.1f} min)",
              flush=True)

    gt = np.array([r["gt_final_coverage"] for r in rows])
    im = np.array([r["wm_final_coverage"] for r in rows])
    summary = {
        "world_model": wm.name, "protocol": args.protocol, "n_policies": len(rows), "seeds": args.seeds, "horizon": args.horizon,
        "spearman": spearman(gt, im), "pearson": float(np.corrcoef(gt, im)[0, 1]),
        "mean_abs_gap": float(np.abs(gt - im).mean()), "mmrv": mmrv(gt, im),
    }
    print(json.dumps(summary, indent=2))
    args.out.write_text(json.dumps({"summary": summary, "policies": rows}, indent=2))


if __name__ == "__main__":
    main()
