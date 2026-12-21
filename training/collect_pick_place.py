# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Collect ModoPickPlace-v0 episodes for world-model training.

``--policy random``: a smooth random walk pulled towards the cube (so it often touches, pushes and
sometimes grabs it). ``--policy expert``: the scripted picker at random-action share 0, 0.1 or 0.25.
Episodes are saved in the same format as the Push-T data (``rgb``, ``state``, ``action``, ...), with
``progress`` in place of ``coverage``.

    python training/collect_pick_place.py --policy random --episodes 2500 --out data/pick_place_random
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")


def collect(job):
    seed, policy, steps, out = job
    from modo_sim.data import episode_path
    from modo_sim.env.pick_place import ModoPickPlaceEnv, PickPlaceExpert, RandomPlay

    path = episode_path(out, seed)
    if path.exists():
        return seed, None
    env = ModoPickPlaceEnv(obs_mode="rgb_state", width=128, height=128)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 7)
    if policy == "random":
        act = RandomPlay(seed=seed + 1_000_003, attract=0.35)
    else:
        act = PickPlaceExpert(float(rng.choice([0.0, 0.1, 0.25])), seed=seed + 1_000_003)
    rgb, state, actions, progress = [obs["rgb"]], [obs["state"]], [], []
    lifted = False
    for _ in range(steps):
        a = act(obs["state"])
        obs, _, _, _, info = env.step(a)
        rgb.append(obs["rgb"])
        state.append(obs["state"])
        actions.append(a)
        progress.append(info["progress"])
        lifted |= info["lifted"]
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rgb=np.stack(rgb), state=np.stack(state).astype(np.float32),
                        action=np.stack(actions).astype(np.float32), progress=np.asarray(progress, np.float32),
                        success=np.asarray(bool(info["is_success"])), seed=np.asarray(seed))
    return seed, (bool(info["is_success"]), lifted, float(info["progress"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", choices=["random", "expert"], required=True)
    p.add_argument("--episodes", type=int, default=2500)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    jobs = [(s, a.policy, a.steps, a.out) for s in range(a.first_seed, a.first_seed + a.episodes)]
    stats = []
    with Pool(a.workers) as pool:
        for i, (_, st) in enumerate(pool.imap_unordered(collect, jobs, chunksize=4)):
            if st:
                stats.append(st)
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(jobs)} episodes", flush=True)
    if stats:
        s = np.array(stats, dtype=float)
        print(f"success {s[:, 0].mean():.2f}, lifted {s[:, 1].mean():.2f}, final progress {s[:, 2].mean():.2f}")


if __name__ == "__main__":
    main()
