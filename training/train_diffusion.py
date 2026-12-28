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

Other pushing tasks (record their expert data locally first):
    python training/generate_dataset.py --env-id ModoPushU-v0 --policy expert --episodes 1000 --out data/pushu_expert
    python training/train_diffusion.py --env-id ModoPushU-v0 --data data/pushu_expert \
        --ckpt-every 10000 --resume runs/dp_pushu/train_state.pt --save runs/dp_pushu/dp_state.pt
On ModoPushTGoal-v0 the policy also observes the target pose (14-D observations). ``--resume`` keeps a full
training state every ``--ckpt-every`` steps, so an interrupted run continues where it stopped.

A small CPU configuration for the insertion task (issue #417; ``--preset insert-cpu``: U-Net widths 32/64/128,
batch 64, 30,000 steps, a checkpoint and training state every 1,000 steps, seeded batch order so that a resumed run
gives exactly the weights of an uninterrupted one):
    python training/generate_dataset.py --env-id ModoInsert-v0 --policy expert --episodes 500 --out data/insert_expert
    python training/train_diffusion.py --preset insert-cpu --data data/insert_expert \
        --resume runs/dp_insert/train_state.pt --save runs/dp_insert/dp_insert.pt
``--batch-order seeded`` draws each epoch's order from its own generator (seed and epoch), so batches do not depend
on where a run was interrupted; the default (``loader``) keeps the original PyTorch data loader order.
``--stop-after N`` ends a session after N steps in total with the training state saved (time-limited sessions).
"""

from __future__ import annotations

import argparse
import copy
import sys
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
from modo_sim.policies.diffusion import DDPM, WORKSPACE, DiffusionPolicy, Normalizer, load_policy, pose_obs  # noqa: F401
from modo_sim.seeding import seed_everything

# ----------------------------------------------------------------------------- data



GOAL_TASKS = ("ModoPushTGoal-v0",)   # the policy also observes the episode's target pose (x, y, yaw)

# Named configurations: each sets defaults that explicit command-line options still override.
PRESETS = {
    "insert-cpu": {"env_id": "ModoInsert-v0", "dims": [32, 64, 128], "batch": 64, "steps": 30_000,
                   "ckpt_every": 1_000, "batch_order": "seeded", "n_infer": 8, "eval_episodes": 20,
                   "save": Path("dp_insert_cpu.pt")},
}


def seeded_batches(n: int, batch: int, seed: int, step: int):
    """Index batches from global step ``step`` on: epoch ``e`` is ``randperm(n)`` from a generator seeded with
    ``(seed, e)``, incomplete last batches dropped, so batch ``k`` is the same whatever step a run starts from."""
    per_epoch = n // batch
    if per_epoch == 0:
        raise ValueError(f"batch {batch} is larger than the dataset ({n} windows)")
    while True:
        epoch, pos = divmod(step, per_epoch)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1_000_003 + epoch))
        for k in range(pos, per_epoch):
            yield perm[k * batch:(k + 1) * batch]
            step += 1


def goal_obs(env_id: str, seed: int) -> np.ndarray | None:
    """The target pose a goal task draws for ``seed`` (appended to every observation), else None."""
    if env_id not in GOAL_TASKS:
        return None
    from modo_sim.bench.protocol import episode_target

    return np.asarray(episode_target(env_id, seed), np.float32)


def load_episodes(data_dir: Path, only_success: bool = True,
                  env_id: str = "ModoPushT-v0") -> list[tuple[np.ndarray, np.ndarray]]:
    """Return per-episode ``(observations (T+1, D), position_actions (T, 2))``.

    Observations are the 11-D states; for a goal task (``ModoPushTGoal-v0``) the episode's target pose is appended
    (D = 14). The scene of ``env_id`` converts the recorded delta actions to position actions.
    """
    from modo_sim.env import scene_path

    backend = MujocoBackend(xml_path=scene_path(env_id))
    episodes = []
    for path in sorted(data_dir.glob("chunk_*/episode_*.npz")):
        ep = load_episode(path)
        if only_success and not bool(ep["success"]):
            continue
        states = ep["state"].astype(np.float32)
        pos_actions = backend.delta_to_position(states[:-1, :2], ep["action"])
        g = goal_obs(env_id, int(ep["seed"]))
        if g is not None:
            states = np.concatenate([states, np.repeat(g[None], len(states), 0)], 1)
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
    seed_everything(args.seed)   # modo_sim.seeding: the same PyTorch stream as torch.manual_seed
    ds = SequenceDataset(episodes, args.obs_horizon, args.pred_horizon, not args.absolute)
    obs_norm, act_norm = Normalizer(ds.obs), Normalizer(ds.act)
    policy = DiffusionPolicy(obs_norm, act_norm, ds.obs.shape[-1], ds.act.shape[-1],
                             args.obs_horizon, args.pred_horizon, args.action_horizon,
                             tuple(args.dims), not args.absolute).to(args.device)
    policy.pose_only = bool(getattr(args, "pose_only", False))
    ema = copy.deepcopy(policy).eval()
    ema.pose_only = policy.pose_only
    n_params = sum(p.numel() for p in policy.net.parameters())
    print(f"Dataset: {len(ds):,} windows from {len(episodes)} episodes; denoiser {n_params / 1e6:.1f}M params")

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0)
    ddpm = DDPM(100)
    opt = torch.optim.AdamW(policy.net.parameters(), lr=1e-4, weight_decay=1e-6)
    warmup = min(500, max(1, args.steps // 10))  # 500 for any real run; shorter for smoke tests
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step, t0, running = 0, time.perf_counter(), 0.0
    resume = getattr(args, "resume", None)
    if resume is not None and Path(resume).exists():  # a training-state file written with --ckpt-every
        st = torch.load(resume, map_location=args.device, weights_only=True)
        policy.load_state_dict(st["policy"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, running = int(st["step"]), float(st["running"])
        torch.set_rng_state(st["torch_rng"])
        print(f"Resumed from {resume} at step {step}", flush=True)
    args.losses = []
    seeded = getattr(args, "batch_order", "loader") == "seeded"
    stop = getattr(args, "stop_after", None)
    end = args.steps if stop is None else min(args.steps, int(stop))

    def batches():
        if seeded:
            for idx in seeded_batches(len(ds), args.batch, args.seed, step):
                yield ds.obs[idx], ds.act[idx]
        else:
            yield from loader

    while step < end:
        for obs, act in batches():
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
            args.losses.append(loss.item())
            step += 1
            if step % args.log_every == 0 or step == args.steps:
                print(f"  step {step:6d}/{args.steps}  loss {running:.4f}  "
                      f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
            if (args.ckpt_every and step % args.ckpt_every == 0) or (stop is not None and step == end < args.steps):
                if args.ckpt_every and step % args.ckpt_every == 0:
                    save(ema, args, args.save.with_name(f"{args.save.stem}_step{step}.pt"), step)
                if resume is not None:  # full training state, so an interrupted run continues with --resume
                    tmp = Path(resume).with_suffix(".tmp")
                    torch.save({"policy": policy.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "step": step, "running": running,
                                "torch_rng": torch.get_rng_state()}, tmp)
                    tmp.replace(resume)
            if step >= end:
                break
    return policy, ema


def save(model: DiffusionPolicy, args, path: Path, step: int) -> None:
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "losses"}
    torch.save({"state_dict": model.state_dict(), "step": step, "config": cfg}, path)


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
            g = goal_obs(env_id, first_seed + k)

            def ob(o, g=g):
                s = o["state"] if g is None else np.concatenate([o["state"], g]).astype(np.float32)
                return policy.observe(s).astype(np.float32)
            hist = [ob(obs)] * policy.To
            best = info["coverage"]
            while True:
                o = torch.from_numpy(np.stack(hist[-policy.To:]))[None].to(device)
                actions = policy.act(o, ddpm, n_infer, gen)[0].cpu().numpy()
                done = False
                for a in actions:
                    obs, _, terminated, truncated, info = env.step(np.clip(a, -1, 1).astype(np.float32))
                    hist.append(ob(obs))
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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Diffusion Policy (state) on Modo Push-T expert demos.")
    p.add_argument("--data", type=Path, default=Path("data/pusht_expert"))
    p.add_argument("--env-id", default="ModoPushT-v0",
                   help="Task of the data and the evaluation: any pushing task (ModoPushT-v0, ModoPushL-v0, "
                        "ModoPushTPosts-v0, ModoPushU-v0, ModoPushTContact-v0, ModoPushTGoal-v0, ModoInsert-v0). The goal task "
                        "also observes the target pose.")
    p.add_argument("--include-failures", action="store_true", help="Also train on episodes that did not succeed.")
    p.add_argument("--resume", type=Path, default=None,
                   help="Training-state file: written every --ckpt-every steps and read at start if it exists.")
    p.add_argument("--steps", type=int, default=100_000, help="Gradient steps.")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--pose-only", action="store_true",
                   help="Observe only poses (pusher x, y; block x, y, cos, sin), never velocities; the policy infers "
                        "motion from its pose history, so it needs --obs-horizon 3 or more. Off by default.")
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
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="Named configuration (insert-cpu: small CPU config for ModoInsert-v0); explicit options win.")
    p.add_argument("--batch-order", choices=("loader", "seeded"), default="loader",
                   help="seeded: each epoch's order from (seed, epoch), so resumed runs match uninterrupted ones.")
    p.add_argument("--stop-after", type=int, default=None,
                   help="End this session after N steps in total, keeping the training state for --resume.")
    args = p.parse_args(argv)
    if args.preset is not None:
        tokens = [t.split("=", 1)[0] for t in (argv if argv is not None else sys.argv[1:])]
        given = {a.dest for a in p._actions if any(o in tokens for o in a.option_strings)}
        for k, v in PRESETS[args.preset].items():
            if k not in given:
                setattr(args, k, v)
    if args.stop_after is not None and args.resume is None:
        p.error("--stop-after needs --resume, where the training state is kept")
    if args.pose_only and args.obs_horizon < 3:
        p.error("--pose-only needs --obs-horizon 3 or more: the policy infers motion from its pose history")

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
    episodes = load_episodes(args.data, only_success=not args.include_failures, env_id=args.env_id)
    if args.pose_only:
        episodes = [(pose_obs(states), actions) for states, actions in episodes]
    _, ema = train(episodes, args)
    if args.stop_after is not None and args.stop_after < args.steps:
        print(f"Stopped after {args.stop_after} steps; run the same command without --stop-after (or a later one) "
              "to continue from --resume", flush=True)
        return
    save(ema, args, args.save, args.steps)
    print(f"Saved {args.save.resolve()}  ({(time.perf_counter() - start) / 60:.1f} min)")

    stats = evaluate(ema, args.eval_episodes, args.eval_first_seed, args.n_infer, args.device, args.seed, args.env_id)
    print(f"\nDiffusion Policy (state) on {args.eval_episodes} unseen seeds: "
          f"success {100 * stats['success_rate']:.0f}%, mean final coverage {stats['mean_final_coverage']:.2f}, "
          f"mean max coverage {stats['mean_max_coverage']:.2f}")
    args.save.with_suffix(".json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
