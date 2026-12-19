# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Record the scripted-expert Push-T rollout replayed in 3D on the website home page.

Tries seeds 0-11, keeps a successful episode close to 160 steps long, and writes the
pusher and T-block poses per step plus the goal pose and block geometry.

    python scripts/website/make_hero_trajectory.py docs/assets/data/hero_pusht.json
"""

from __future__ import annotations

import json
import sys

import gymnasium as gym

import modo_sim  # noqa: F401  (registers the environments)
from modo_sim.experts import PushTExpert


def record(seed: int):
    env = gym.make("ModoPushT-v0", obs_mode="state")
    obs, _ = env.reset(seed=seed)
    b = env.unwrapped.backend
    expert = PushTExpert(b)
    frames, coverage = [], []
    for _ in range(300):
        p = b.get_proprio_state()
        txy, tyaw, _ = b.get_t_block_state()
        frames.append([round(float(v), 4) for v in (p[0], p[1], txy[0], txy[1], tyaw)])
        obs, _, term, trunc, info = env.step(expert(obs))
        coverage.append(round(float(info["coverage"]), 3))
        if term or trunc:
            break
    gxy, gyaw = b.get_target_pose()
    return b, frames, coverage, [float(gxy[0]), float(gxy[1]), float(gyaw)]


def main(out: str) -> None:
    best = None
    for seed in range(12):
        b, frames, coverage, goal = record(seed)
        print(seed, len(frames), coverage[-1], file=sys.stderr)
        if coverage[-1] > 0.9 and len(frames) > 60 and (best is None or abs(len(frames) - 160) < abs(len(best[2]) - 160)):
            best = (seed, b, frames, coverage, goal)
    seed, b, frames, coverage, goal = best
    data = {
        "source": f"ModoPushT-v0, scripted expert (PushTExpert), seed {seed}, MuJoCo physics, dt 0.02",
        "dt": 0.02,
        "goal": goal,
        "t_boxes": [[list(map(float, c)), list(map(float, h))] for c, h in b.t_boxes],
        "pusher_radius": 0.022,
        "workspace": 0.37,
        "frames": frames,
        "coverage": coverage,
    }
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("chosen seed", seed, len(frames), "steps", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/assets/data/hero_pusht.json")
