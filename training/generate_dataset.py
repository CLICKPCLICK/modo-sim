# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Generate a ModoPushT-v0 dataset of episodes in parallel.

Examples:
    # 10,000 random-interaction episodes of 200 steps (world-model training data)
    python training/generate_dataset.py --policy random --episodes 10000 --workers 8 --out data/pusht_random

    # 1,000 solved expert demonstrations (imitation-learning data)
    python training/generate_dataset.py --policy expert --episodes 1000 --workers 8 --out data/pusht_expert

    # short branches with noisy expert actions: 10 branches of 15 steps from each of 500 expert runs
    python training/generate_dataset.py --policy expert-branches --episodes 500 --branches 10 \
        --branch-len 15 --branch-noise 0.3 --out data/pusht_branches

Each episode is one compressed .npz file, 1,000 per chunk_XXX sub-folder (see
modo_sim/data.py for the arrays).
The run also writes metadata.json (settings, versions, per-episode stats) and manifest.json (the SHA-256 of every
episode file; check a copy with ``python -m modo_sim.data verify DIR``).
Re-running with the same --out skips episodes that already exist, so an
interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time

import mujoco
import numpy as np

import modo_sim
from modo_sim.data import EpisodeStats, collect_episode, collect_expert_branches, episode_path


def _work(args: tuple) -> list[EpisodeStats]:
    seed, policy, max_steps, out_dir, env_id, branch = args
    if policy == "expert-branches":
        return [st for _, st in collect_expert_branches(seed, branch["n"], branch["len"], branch["noise"], max_steps,
                                                        out_dir, env_id=env_id)]
    _, stats = collect_episode(seed, policy=policy, max_steps=max_steps, out_dir=out_dir, env_id=env_id)
    return [stats]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a ModoPushT-v0 episode dataset.")
    parser.add_argument("--env-id", default="ModoPushT-v0", help="ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.")
    parser.add_argument("--policy", choices=["random", "expert", "expert-branches"], default="random")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Number of episodes (expert-branches: expert runs to branch from).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Steps per episode (random: 200, expert and the expert run of expert-branches: 300).")
    parser.add_argument("--branches", type=int, default=10, help="expert-branches: branches per expert run.")
    parser.add_argument("--branch-len", type=int, default=15, help="expert-branches: steps per branch.")
    parser.add_argument("--branch-noise", type=float, default=0.3,
                        help="expert-branches: standard deviation of the Gaussian noise added to the expert's actions.")
    parser.add_argument("--first-seed", type=int, default=0, help="Seed of the first episode.")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1), help="Parallel processes.")
    parser.add_argument("--out", type=Path, default=Path("data/pusht_random"), help="Output folder.")
    args = parser.parse_args()

    max_steps = args.max_steps or (200 if args.policy == "random" else 300)
    from modo_sim.bench.splits import seed_overlaps

    for split, runs in seed_overlaps(range(args.first_seed, args.first_seed + args.episodes)).items():
        if runs:  # a warning, not an error: the generator itself is not wrong, the data use would be
            text = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)
            print(f"warning: seeds {text} are {split} start states of the benchmark; training on them would leak "
                  "evaluation states into the data (scripts/check_seed_leakage.py)", file=sys.stderr)
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed = args.branches if args.policy == "expert-branches" else 1
    seeds = [s for s in range(args.first_seed, args.first_seed + args.episodes)
             if not all(episode_path(args.out, s * per_seed + j).exists() for j in range(per_seed))]
    print(f"{args.policy} policy, {max_steps} steps/episode, {len(seeds)} episodes to go "
          f"({args.episodes - len(seeds)} already done), {args.workers} workers -> {args.out}")

    stats: list[EpisodeStats] = []
    start = time.perf_counter()
    branch = {"n": args.branches, "len": args.branch_len, "noise": args.branch_noise}
    jobs = [(s, args.policy, max_steps, str(args.out), args.env_id, branch) for s in seeds]
    ctx = mp.get_context("spawn")  # fresh processes: safe with OpenGL rendering on every OS
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = [pool.submit(_work, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            stats.extend(fut.result())
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                rate = i / (time.perf_counter() - start)
                eta = (len(jobs) - i) / max(rate, 1e-9)
                print(f"  {i}/{len(jobs)} episodes  ({rate:.2f}/s, about {eta / 60:.0f} min left)")

    stats.sort(key=lambda s: s.seed)
    files = sorted(args.out.glob("chunk_*/episode_*.npz"))
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    meta_path = args.out / "metadata.json"
    previous = json.loads(meta_path.read_text())["episodes"] if meta_path.exists() else []
    done = {e["seed"]: e for e in previous}
    done.update({s.seed: {k: v for k, v in asdict(s).items() if k != "path"} for s in stats})
    meta = {
        "dataset": f"{args.env_id} {args.policy} episodes",
        "env_id": args.env_id,
        "creator": "Priyanshu Yadav",
        "modo_sim_version": modo_sim.__version__,
        "mujoco_version": mujoco.__version__,
        "python": platform.python_version(),
        "policy": args.policy,
        "max_steps": max_steps,
        **({"branches_per_run": args.branches, "branch_len": args.branch_len, "branch_noise": args.branch_noise}
           if args.policy == "expert-branches" else {}),
        "image_shape": [128, 128, 3],
        "num_episodes": len(files),
        "size_mb": round(total_mb, 1),
        "success_rate": float(np.mean([e["success"] for e in done.values()])) if done else 0.0,
        "mean_contact_fraction": float(np.mean([e["contact_fraction"] for e in done.values()])) if done else 0.0,
        "episodes": [done[k] for k in sorted(done)],
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    from modo_sim.data import write_manifest

    write_manifest(args.out)  # SHA-256 of every episode file; check with python -m modo_sim.data verify DIR
    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed / 60:.1f} min: {len(files)} episodes, {total_mb:,.0f} MB, "
          f"success {100 * meta['success_rate']:.0f}%, contact {100 * meta['mean_contact_fraction']:.0f}% of steps")


if __name__ == "__main__":
    main()
