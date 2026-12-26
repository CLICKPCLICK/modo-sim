# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write the golden physics trajectories used by tests/test_golden_physics.py.

For each task: 5 seeds, each reset with that seed and stepped 100 times. Pushing tasks use a noisy chase
controller (steer the pusher at the block, plus noise from a NumPy generator with the same seed) so the
pusher really touches and moves the block; pick-and-place uses the noise alone; the state observation after every 25 steps and at the end is stored. Any change
in the scene files, the simulator or MuJoCo's numerics that changes an outcome makes the test fail, so a
silent ground-truth drift (as between runs 57 and 61a) is caught at once.

Regenerate only on purpose (a new scene version or a deliberate MuJoCo upgrade), and say so in the changelog:
    python scripts/make_golden.py                       # every task
    python scripts/make_golden.py ModoPushU-v0          # only the tasks named

``ModoArmPushT-v0`` is experimental: its golden file guards the scene, not a benchmark track.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import modo_sim  # noqa: F401  registers the environments

TASKS = ["ModoPushT-v0", "ModoPushL-v0", "ModoPushTPosts-v0", "ModoPickPlace-v1",
         "ModoPushU-v0", "ModoPushTContact-v0", "ModoPushTGoal-v0", "ModoArmPushT-v0",
         "ModoPushTPatches-v0"]
EXPERIMENTAL = {"ModoArmPushT-v0"}
SEEDS = [0, 1, 2, 3, 4]
STEPS = 100
OUT = Path(__file__).resolve().parents[1] / "tests" / "data"


def rollout(task: str, seed: int) -> np.ndarray:
    env = gym.make(task, obs_mode="state")
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    shape = env.action_space.shape
    snaps = []
    for t in range(1, STEPS + 1):
        a = rng.uniform(-1.0, 1.0, size=shape)
        state = obs["state"] if isinstance(obs, dict) else obs
        if shape == (2,):  # pushing tasks: chase the block (pusher xy at 0:2, block xy at 4:6) so contact happens
            a = np.clip((state[4:6] - state[0:2]) / 0.02, -1.0, 1.0) * 0.8 + 0.4 * a
        obs, *_ = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
        if t % 25 == 0:
            snaps.append(np.asarray(obs["state"] if isinstance(obs, dict) else obs, dtype=np.float64))
    env.close()
    return np.stack(snaps)


def main(tasks: list[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(tasks or ()) - set(TASKS))
    if unknown:
        raise SystemExit(f"unknown task(s) {unknown}; choose from {TASKS}")
    for task in tasks or TASKS:
        states = np.stack([rollout(task, s) for s in SEEDS])
        np.savez_compressed(OUT / f"golden_{task}.npz", states=states, seeds=np.array(SEEDS),
                            mujoco_version=np.array(mujoco.__version__))
        print(task, states.shape)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
