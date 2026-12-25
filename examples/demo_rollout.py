# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushT-v0 demo: FPS benchmark, a solved episode saved as a GIF, and expert success rate.

Usage:
    python examples/demo_rollout.py                 # benchmark + GIF of a solved episode
    python examples/demo_rollout.py --eval 20       # also measure expert success over 20 seeds
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from PIL import Image

import modo_sim  # noqa: F401  # Registers "ModoPushT-v0" and "ModoPushL-v0"

from modo_sim.experts import PushTExpert

ENV_ID = "ModoPushT-v0"


def benchmark_fps(obs_mode: str, n_steps: int = 200, seed: int = 0) -> float:
    """Raw environment throughput with random actions (no policy cost)."""
    env = gym.make(ENV_ID, obs_mode=obs_mode)
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        start = time.perf_counter()
        for _ in range(n_steps):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
        elapsed = time.perf_counter() - start
    finally:
        env.close()
    return n_steps / max(elapsed, 1e-9)


def expert_episode(seed: int, record: bool = False) -> tuple[dict, list[Image.Image]]:
    """Run the scripted expert for one episode; optionally record RGB frames."""
    env = gym.make(ENV_ID, obs_mode="rgb_state" if record else "state")
    frames: list[Image.Image] = []
    try:
        obs, info = env.reset(seed=seed)
        expert = PushTExpert(env.unwrapped.backend)
        if record:
            frames.append(Image.fromarray(obs["rgb"], mode="RGB"))
        steps = 0
        while True:
            obs, _, terminated, truncated, info = env.step(expert(obs))
            steps += 1
            if record:
                frames.append(Image.fromarray(obs["rgb"], mode="RGB"))
            if terminated or truncated:
                break
    finally:
        env.close()
    result = {
        "seed": seed,
        "success": bool(info["is_success"]),
        "steps": steps,
        "coverage": float(info["coverage"]),
    }
    return result, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="ModoPushT-v0 benchmark, expert GIF and success rate.")
    parser.add_argument("--env-id", default="ModoPushT-v0", help="ModoPushT-v0, ModoPushL-v0, ModoPushTPosts-v0 or ModoPushU-v0.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the recorded episode.")
    parser.add_argument("--eval", type=int, default=0, help="Also evaluate the expert on this many seeds.")
    parser.add_argument("--output", type=Path, default=Path("demo_rollout.gif"), help="GIF output path.")
    args = parser.parse_args()
    global ENV_ID
    ENV_ID = args.env_id

    print(f"Headless state-only : {benchmark_fps('state'):,.0f} steps/s")
    print(f"RGB 128x128 render  : {benchmark_fps('rgb_state'):,.0f} steps/s")

    result, frames = expert_episode(args.seed, record=True)
    status = "solved" if result["success"] else "not solved"
    print(f"Expert, seed {args.seed}: {status} in {result['steps']} steps, coverage {result['coverage']:.2f}")

    # Hold the final frame for a second so the solved pose is visible.
    frames += [frames[-1]] * 25
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    print(f"Saved {output_path} ({len(frames)} frames, {output_path.stat().st_size / 1024:.0f} KiB)")

    if args.eval > 0:
        results = [expert_episode(seed)[0] for seed in range(args.eval)]
        solved = [r for r in results if r["success"]]
        median_steps = float(np.median([r["steps"] for r in solved])) if solved else float("nan")
        print(
            f"Expert success: {len(solved)}/{args.eval} seeds "
            f"({100.0 * len(solved) / args.eval:.0f}%), median {median_steps:.0f} steps when solved"
        )


if __name__ == "__main__":
    main()
