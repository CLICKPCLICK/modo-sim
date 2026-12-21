# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train PPO (Stable-Baselines3) on a Modo task with zero Modo-specific glue code.

This shows the plug-in promise: any Gymnasium-compatible RL library works on Modo
unchanged. Push-T is a hard task for PPO, so a short CPU run will not solve it;
the script reports how the trained policy compares with random actions.

Usage:
    pip install "stable-baselines3>=2.3"
    python training/train_ppo.py --timesteps 100000 --n-envs 8
    python training/train_ppo.py --env-id ModoPushL-v0 --timesteps 2000 --eval-episodes 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import modo_sim  # noqa: F401  # Registers the Modo tasks


def evaluate(policy, n_episodes: int, seed: int, env_id: str) -> dict[str, float]:
    """Mean final distance, final coverage and success rate. ``policy`` is ``obs -> action``."""
    env = gym.make(env_id, obs_mode="state")
    dists, covs, wins = [], [], []
    try:
        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed + ep)
            while True:
                obs, _, terminated, truncated, info = env.step(policy(obs))
                if terminated or truncated:
                    break
            dists.append(info["pos_distance"])
            covs.append(info["coverage"])
            wins.append(float(info["is_success"]))
    finally:
        env.close()
    return {
        "final_distance_m": float(np.mean(dists)),
        "final_coverage": float(np.mean(covs)),
        "success_rate": float(np.mean(wins)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on a Modo task (state observations).")
    parser.add_argument("--env-id", default="ModoPushT-v0", help="Task: ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total environment steps.")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel environments.")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Evaluation episodes.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--save", type=Path, help="Model output path (default: ppo_modo_<task>.zip).")
    args = parser.parse_args()
    task = args.env_id.removeprefix("Modo").removesuffix("-v0").lower()
    save_path = args.save or Path(f"ppo_modo_{task}.zip")

    # The standard Gymnasium path: build vectorised envs from the registered id.
    vec_env = make_vec_env(args.env_id, n_envs=args.n_envs, seed=args.seed, env_kwargs={"obs_mode": "state"})
    model = PPO("MultiInputPolicy", vec_env, n_steps=512, batch_size=256, gamma=0.99, seed=args.seed, verbose=0)
    print(f"Training PPO for {args.timesteps:,} steps on {args.n_envs} envs ...")
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    model.save(save_path)
    vec_env.close()
    print(f"Saved {save_path.resolve()}")

    rng = np.random.default_rng(args.seed)
    random_stats = evaluate(
        lambda _obs: rng.uniform(-1, 1, size=2).astype(np.float32), args.eval_episodes, 10_000, args.env_id
    )
    ppo_stats = evaluate(
        lambda obs: model.predict(obs, deterministic=True)[0], args.eval_episodes, 10_000, args.env_id
    )

    print(f"\n{'':10s}{'final dist (m)':>16s}{'coverage':>10s}{'success':>9s}")
    for name, stats in (("random", random_stats), ("PPO", ppo_stats)):
        print(
            f"{name:10s}{stats['final_distance_m']:16.3f}{stats['final_coverage']:10.2f}"
            f"{100 * stats['success_rate']:8.0f}%"
        )


if __name__ == "__main__":
    main()
