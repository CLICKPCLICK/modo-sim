# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a pretrained LeRobot policy on Modo's CPU Push-T environment.

Usage:
    python examples/evaluate_lerobot_policy.py clickpclick/modo-pusht-diffusion --episodes 10

Requires Modo's ``train`` extra and LeRobot. The policy is loaded from a Hub repo ID or a local
``save_pretrained`` folder. The environment uses state observations; image features, when the
checkpoint requires them, are rendered by Modo's LeRobot adapter.
"""

from __future__ import annotations

import argparse

import gymnasium as gym

import modo_sim  # noqa: F401  # Registers "ModoPushT-v0".


def evaluate(policy, episodes: int = 5, seed: int = 0, max_episode_steps: int = 300) -> tuple[int, int]:
    """Run a policy for seeded episodes and return ``(successes, episodes)``."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if max_episode_steps < 1:
        raise ValueError("max_episode_steps must be at least 1")

    env = gym.make(
        "ModoPushT-v0",
        obs_mode="state",
        action_mode="position",
        max_episode_steps=max_episode_steps,
    )
    successes = 0
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            observation, _ = env.reset(seed=episode_seed)
            policy.reset(episode_seed)
            history = [observation["state"]]
            while True:
                action = policy(history)
                observation, _, terminated, truncated, info = env.step(action)
                history.append(observation["state"])
                if terminated or truncated:
                    successes += bool(info["is_success"])
                    break
    finally:
        env.close()
    return successes, episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a LeRobot policy on ModoPushT-v0.")
    parser.add_argument("policy", help="Hub repo ID or local LeRobot save_pretrained folder")
    parser.add_argument("--episodes", type=int, default=5, help="number of seeded episodes (default: 5)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the first episode")
    parser.add_argument("--convention", choices=("modo", "gym_pusht"), default="modo",
                        help="coordinate convention used by the checkpoint (default: modo)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    try:
        from modo_sim.bench.lerobot_policy import LeRobotPolicy
        policy = LeRobotPolicy(args.policy, convention=args.convention, device="cpu")
    except ImportError:
        parser.error("install modo-sim[train] and LeRobot to load a pretrained policy")

    try:
        successes, total = evaluate(policy, episodes=args.episodes, seed=args.seed)
    finally:
        policy.close()
    print(f"Success rate: {successes}/{total} episodes ({100 * successes / total:.1f}%)")


if __name__ == "__main__":
    main()
