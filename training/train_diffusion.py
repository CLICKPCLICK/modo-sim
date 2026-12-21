# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Diffusion Policy baseline (state observations) on the Modo Push-T expert demos.

A compact, dependency-free re-implementation of the CNN-based Diffusion Policy of
Chi et al. (2023, arXiv:2303.04137) with the settings that paper uses for Push-T:

* observation horizon ``To=2``, action prediction horizon ``Tp=16``, executed ``Ta=8``
* 1-D conditional U-Net denoiser with FiLM conditioning on the observations
* DDPM with 100 training steps (squared-cosine schedule), DDIM sampling at test time
* **position actions** (the paper found position control works far better than
  velocity control); the expert's delta actions are converted exactly with
  ``MujocoBackend.delta_to_position`` and the policy runs ``action_mode="position"``.
  The network predicts the 16 targets *relative to the current pusher position*
  (as in UMI-style relative trajectories), which learns much faster than absolute
  targets; they are turned back into absolute targets before execution
* an EMA copy of the weights is used for evaluation

Evaluation reports both Modo's strict success rule (coverage >= 0.95) and the
paper-style score (maximum coverage reached during the episode) so the numbers can
be compared with the literature.

Usage:
    pip install -e ".[train]"
    hf download clickpclick/modo-pusht --repo-type dataset --include "pusht_expert/*" --local-dir data
    python training/train_diffusion.py --data data/pusht_expert --steps 100000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

import modo_sim  # noqa: F401  # Registers "ModoPushT-v0"
from modo_sim.data import load_episode
from modo_sim.physics.mujoco_backend import MujocoBackend
from modo_sim.policies.diffusion import DDPM, WORKSPACE, DiffusionPolicy, Normalizer, load_policy  # noqa: F401

# ----------------------------------------------------------------------------- data



def load_episodes(data_dir: Path, only_success: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return per-episode ``(states (T+1, 11), position_actions (T, 2))``."""
    backend = MujocoBackend()
    episodes = []
    for path in sorted(data_dir.glob("chunk_*/episode_*.npz")):
        ep = load_episode(path)
        if only_success and not bool(ep["success"]):
            continue
        states = ep["state"].astype(np.float32)
        pos_actions = backend.delta_to_position(states[:-1, :2], ep["action"])
        episodes.append((states, pos_actions))
    backend.close()
    if not episodes:
        raise SystemExit(f"No episodes found under {data_dir}/chunk_*/")
    return episodes


class SequenceDataset(torch.utils.data.Dataset):
    """Windows of ``To`` observations and ``Tp`` future actions, padded at the edges."""

    def __init__(self, episodes, obs_horizon: int, pred_horizon: int, relative: bool = True) -> None:
        self.obs, self.act = [], []
        for states, actions in episodes:
            T = len(actions)
            for t in range(T):
                o_idx = np.clip(np.arange(t - obs_horizon + 1, t + 1), 0, None)
                a_idx = np.clip(np.arange(t, t + pred_horizon), None, T - 1)
                self.obs.append(states[o_idx])
                a = actions[a_idx]
                if relative:  # targets relative to the current pusher position
                    a = a - states[t, :2] / WORKSPACE
                self.act.append(a)
        self.obs = torch.from_numpy(np.stack(self.obs))
        self.act = torch.from_numpy(np.stack(self.act))

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, i):
        return self.obs[i], self.act[i]


# ----------------------------------------------------------------------------- train / eval


def train(episodes, args) -> tuple[DiffusionPolicy, DiffusionPolicy]:
    torch.manual_seed(args.seed)
    ds = SequenceDataset(episodes, args.obs_horizon, args.pred_horizon, not args.absolute)
    obs_norm, act_norm = Normalizer(ds.obs), Normalizer(ds.act)
    policy = DiffusionPolicy(obs_norm, act_norm, ds.obs.shape[-1], ds.act.shape[-1],
                             args.obs_horizon, args.pred_horizon, args.action_horizon,
                             tuple(args.dims), not args.absolute).to(args.device)
    ema = copy.deepcopy(policy).eval()
    n_params = sum(p.numel() for p in policy.net.parameters())
    print(f"Dataset: {len(ds):,} windows from {len(episodes)} episodes; denoiser {n_params / 1e6:.1f}M params")

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0)
    ddpm = DDPM(100)
    opt = torch.optim.AdamW(policy.net.parameters(), lr=1e-4, weight_decay=1e-6)
    warmup = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step, t0, running = 0, time.perf_counter(), 0.0
    while step < args.steps:
        for obs, act in loader:
            obs, act = obs.to(args.device), act.to(args.device)
            x0 = policy.act_norm.normalize(act)
            noise = torch.randn_like(x0)
            t = torch.randint(0, ddpm.n, (x0.shape[0],), device=args.device)
            loss = F.mse_loss(policy.net(ddpm.add_noise(x0, noise, t), t, policy.cond(obs)), noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            # EMA with warm-up (power 0.75), as in the reference implementation.
            decay = min(0.9999, 1 - (1 + step) ** -0.75)
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), policy.parameters()):
                    pe.mul_(decay).add_(p.detach(), alpha=1 - decay)
            running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
            step += 1
            if step % args.log_every == 0 or step == args.steps:
                print(f"  step {step:6d}/{args.steps}  loss {running:.4f}  "
                      f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
            if args.ckpt_every and step % args.ckpt_every == 0:
                save(ema, args, args.save.with_name(f"{args.save.stem}_step{step}.pt"), step)
            if step >= args.steps:
                break
    return policy, ema


def save(model: DiffusionPolicy, args, path: Path, step: int) -> None:
    torch.save({"state_dict": model.state_dict(), "step": step,
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}, path)


def evaluate(policy: DiffusionPolicy, n_episodes: int, first_seed: int, n_infer: int = 16,
             device: str = "cpu", seed: int = 0, env_id: str = "ModoPushT-v0") -> dict[str, float]:
    """Closed-loop rollouts on unseen seeds with ``action_mode="position"``."""
    env = gym.make(env_id, obs_mode="state", action_mode="position")
    ddpm = DDPM(100)
    gen = torch.Generator(device=device).manual_seed(seed)
    wins, final_cov, max_cov = [], [], []
    policy.eval()
    try:
        for k in range(n_episodes):
            obs, info = env.reset(seed=first_seed + k)
            hist = [obs["state"]] * policy.To
            best = info["coverage"]
            while True:
                o = torch.from_numpy(np.stack(hist[-policy.To:]))[None].to(device)
                actions = policy.act(o, ddpm, n_infer, gen)[0].cpu().numpy()
                done = False
                for a in actions:
                    obs, _, terminated, truncated, info = env.step(np.clip(a, -1, 1).astype(np.float32))
                    hist.append(obs["state"])
                    best = max(best, info["coverage"])
                    if terminated or truncated:
                        done = True
                        break
                if done:
                    break
            wins.append(float(info["is_success"]))
            final_cov.append(info["coverage"])
            max_cov.append(best)
    finally:
        env.close()
    return {"success_rate": float(np.mean(wins)), "mean_final_coverage": float(np.mean(final_cov)),
            "mean_max_coverage": float(np.mean(max_cov)), "n_episodes": n_episodes}


def main() -> None:
    p = argparse.ArgumentParser(description="Diffusion Policy (state) on Modo Push-T expert demos.")
    p.add_argument("--data", type=Path, default=Path("data/pusht_expert"))
    p.add_argument("--env-id", default="ModoPushT-v0", help="Task used for evaluation: ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    p.add_argument("--steps", type=int, default=100_000, help="Gradient steps.")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--pred-horizon", type=int, default=16)
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--dims", type=int, nargs=3, default=[128, 256, 512], help="U-Net channel widths.")
    p.add_argument("--absolute", action="store_true",
                   help="Predict absolute targets (default: relative to the current pusher position).")
    p.add_argument("--n-infer", type=int, default=16, help="DDIM denoising steps at test time.")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-first-seed", type=int, default=100_000, help="Seeds unseen in the dataset.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=0, help="Also save EMA checkpoints every N steps (0 = off).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save", type=Path, default=Path("dp_pusht_state.pt"))
    p.add_argument("--eval-ckpts", type=Path, nargs="+", help="Only evaluate these checkpoints (no training).")
    args = p.parse_args()

    if args.eval_ckpts:
        results = {}
        for ck in args.eval_ckpts:
            stats = evaluate(load_policy(ck, args.device), args.eval_episodes, args.eval_first_seed,
                             args.n_infer, args.device, args.seed, args.env_id)
            results[ck.name] = stats
            print(f"{ck.name}: success {100 * stats['success_rate']:.0f}%, "
                  f"final cov {stats['mean_final_coverage']:.2f}, max cov {stats['mean_max_coverage']:.2f}", flush=True)
        Path("dp_eval_results.json").write_text(json.dumps(results, indent=2))
        return

    start = time.perf_counter()
    args.save.parent.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.data)
    _, ema = train(episodes, args)
    save(ema, args, args.save, args.steps)
    print(f"Saved {args.save.resolve()}  ({(time.perf_counter() - start) / 60:.1f} min)")

    stats = evaluate(ema, args.eval_episodes, args.eval_first_seed, args.n_infer, args.device, args.seed, args.env_id)
    print(f"\nDiffusion Policy (state) on {args.eval_episodes} unseen seeds: "
          f"success {100 * stats['success_rate']:.0f}%, mean final coverage {stats['mean_final_coverage']:.2f}, "
          f"mean max coverage {stats['mean_max_coverage']:.2f}")
    args.save.with_suffix(".json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
