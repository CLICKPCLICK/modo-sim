# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Collect random-action transitions from vectorised Modo environments and save them as ``.npz``.

    python examples/vector_collect.py --num-envs 8 --steps 500 --out data/random_vec.npz

Each step is one batched call over ``num_envs`` copies (``modo_sim.make_vec``). Finished copies reset
themselves on the next step (Gymnasium's next-step autoreset); that step's action is ignored, so it is
dropped and only real transitions ``(obs, action, reward, next_obs, terminated, truncated)`` are saved.
The same ``--seed`` gives the same file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import modo_sim


def collect(num_envs: int = 8, steps: int = 500, seed: int = 0, env_id: str = "ModoPushT-v0",
            vectorization_mode: str = "async") -> dict[str, np.ndarray]:
    """Run ``steps`` batched random steps and return the transitions as arrays (first axis: transition)."""
    envs = modo_sim.make_vec(num_envs=num_envs, vectorization_mode=vectorization_mode, env_id=env_id,
                             obs_mode="state")
    try:
        envs.action_space.seed(seed)
        obs = envs.reset(seed=seed)[0]["state"]          # state observations: a dict with key "state"
        just_reset = np.zeros(num_envs, dtype=bool)
        out: dict[str, list[np.ndarray]] = {k: [] for k in
                                            ("obs", "action", "reward", "next_obs", "terminated", "truncated", "env")}
        for _ in range(steps):
            action = envs.action_space.sample()
            next_obs, reward, terminated, truncated, _ = envs.step(action)
            next_obs = next_obs["state"]
            keep = ~just_reset                     # a step right after an episode ended only resets that copy
            for k, v in (("obs", obs), ("action", action), ("reward", reward), ("next_obs", next_obs),
                         ("terminated", terminated), ("truncated", truncated), ("env", np.arange(num_envs))):
                out[k].append(np.asarray(v)[keep])
            just_reset = np.logical_or(terminated, truncated)
            obs = next_obs
    finally:
        envs.close()
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=500, help="Batched steps (transitions = about num_envs x steps).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--sync", action="store_true", help="Run the copies in this process instead of subprocesses.")
    p.add_argument("--out", type=Path, default=Path("data/random_vec.npz"))
    a = p.parse_args()
    data = collect(a.num_envs, a.steps, a.seed, a.env_id, "sync" if a.sync else "async")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **data)
    print(f"saved {len(data['action'])} transitions from {a.num_envs} environments to {a.out}")


if __name__ == "__main__":
    main()
