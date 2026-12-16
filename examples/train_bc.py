# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Behaviour cloning (BC) baseline on the Modo Push-T expert demonstrations.

Learns state -> action from ``PushTExpert`` demos with a small MLP, then tests the
learned policy in ModoPushT-v0 on seeds it never saw.

With ``--chunk K`` the network predicts the next K actions at once and the policy
executes the first ``--execute`` of them before asking again ("action chunking").
On this data chunking did not help (see README), so the default is one action.

Usage:
    pip install -e ".[train]"
    hf download clickpclick/modo-pusht --repo-type dataset --include "pusht_expert/*" --local-dir data
    python examples/train_bc.py --data data/pusht_expert
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn

import modo_sim  # noqa: F401  # Registers "ModoPushT-v0"
from modo_sim.data import load_episode


def load_demos(data_dir: Path, chunk: int, only_success: bool = True):
    """Return per-episode (states, action-chunk targets) arrays."""
    episodes = []
    for path in sorted(data_dir.glob("chunk_*/episode_*.npz")):
        ep = load_episode(path)
        if only_success and not bool(ep["success"]):
            continue
        states, actions = ep["state"][:-1], ep["action"]
        # Target for step t: actions t .. t+chunk-1, padded with zeros (the pusher stops) past the end.
        padded = np.concatenate([actions, np.zeros((chunk - 1, 2), dtype=np.float32)], axis=0)
        targets = np.stack([padded[t : t + chunk].reshape(-1) for t in range(len(actions))])
        episodes.append((states.astype(np.float32), targets.astype(np.float32)))
    if not episodes:
        raise SystemExit(f"No episodes found under {data_dir}/chunk_*/")
    return episodes


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, out_dim: int, hidden: int = 512, layers: int = 3) -> None:
        super().__init__()
        blocks, d = [], obs_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        blocks.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*blocks)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std)


def train(episodes, chunk: int, epochs: int, seed: int) -> tuple[MLPPolicy, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_val = max(1, len(episodes) // 10)
    val = [episodes[i] for i in order[:n_val]]
    tr = [episodes[i] for i in order[n_val:]]
    x = torch.from_numpy(np.concatenate([e[0] for e in tr]))
    y = torch.from_numpy(np.concatenate([e[1] for e in tr]))
    xv = torch.from_numpy(np.concatenate([e[0] for e in val]))
    yv = torch.from_numpy(np.concatenate([e[1] for e in val]))

    model = MLPPolicy(x.shape[1], y.shape[1])
    model.obs_mean.copy_(x.mean(0))
    model.obs_std.copy_(x.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 1024):
            idx = perm[i : i + 1024]
            loss = nn.functional.mse_loss(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_loss = nn.functional.mse_loss(model(xv), yv).item()
            print(f"  epoch {epoch + 1:3d}/{epochs}  train {loss.item():.4f}  val {val_loss:.4f}")
    print(f"Trained on {len(x):,} steps from {len(tr)} episodes ({len(val)} held out).")
    return model, val_loss


def evaluate(model: MLPPolicy, chunk: int, execute: int, n_episodes: int, first_seed: int,
             env_id: str = "ModoPushT-v0") -> dict[str, float]:
    """Run the policy on unseen seeds; report success rate, coverage and steps."""
    env = gym.make(env_id, obs_mode="state")
    wins, covs, steps = [], [], []
    model.eval()
    try:
        for k in range(n_episodes):
            obs, info = env.reset(seed=first_seed + k)
            queue: list[np.ndarray] = []
            n = 0
            while True:
                if not queue:
                    with torch.no_grad():
                        out = model(torch.from_numpy(obs["state"]).float()[None])[0].numpy()
                    queue = list(out.reshape(chunk, 2)[:execute])
                obs, _, terminated, truncated, info = env.step(np.clip(queue.pop(0), -1, 1).astype(np.float32))
                n += 1
                if terminated or truncated:
                    break
            wins.append(float(info["is_success"]))
            covs.append(info["coverage"])
            steps.append(n)
    finally:
        env.close()
    return {
        "success_rate": float(np.mean(wins)),
        "mean_final_coverage": float(np.mean(covs)),
        "median_steps_when_solved": float(np.median([s for s, w in zip(steps, wins) if w])) if any(wins) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Behaviour cloning on Modo Push-T expert demos.")
    parser.add_argument("--data", type=Path, default=Path("data/pusht_expert"), help="Folder with chunk_*/ episodes.")
    parser.add_argument("--chunk", type=int, default=1, help="Actions predicted per query.")
    parser.add_argument("--execute", type=int, default=1, help="Actions executed before querying again.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--env-id", default="ModoPushT-v0", help="Task to evaluate on (match the data).")
    parser.add_argument("--eval-first-seed", type=int, default=100_000, help="Seeds unseen in the dataset.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, default=Path("bc_pusht.pt"))
    args = parser.parse_args()
    if not 1 <= args.execute <= args.chunk:
        raise SystemExit("--execute must be between 1 and --chunk")

    start = time.perf_counter()
    episodes = load_demos(args.data, args.chunk)
    model, _ = train(episodes, args.chunk, args.epochs, args.seed)
    torch.save({"state_dict": model.state_dict(), "chunk": args.chunk, "execute": args.execute}, args.save)
    print(f"Saved {args.save.resolve()}  ({(time.perf_counter() - start) / 60:.1f} min)")

    stats = evaluate(model, args.chunk, args.execute, args.eval_episodes, args.eval_first_seed, args.env_id)
    print(
        f"\nBC (chunk {args.chunk}, execute {args.execute}) on {args.eval_episodes} unseen seeds: "
        f"success {100 * stats['success_rate']:.0f}%, mean final coverage {stats['mean_final_coverage']:.2f}, "
        f"median {stats['median_steps_when_solved']:.0f} steps when solved"
    )


if __name__ == "__main__":
    main()
