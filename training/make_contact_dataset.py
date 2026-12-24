# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Expert and random episodes for ModoPushTContact-v0, in the same format as the Push-T datasets.

Each episode is one compressed ``.npz`` (``rgb``, ``state``, ``action``, ``reward``, ``coverage``,
``success``, ``seed``), 1,000 per ``chunk_XXX`` folder, written by ``modo_sim.data.collect_episode``, so every
loader and training script for ``clickpclick/modo-pusht`` reads it unchanged. A ``metadata.json`` per folder
records the task, policy, seeds and summary statistics.

    python training/make_contact_dataset.py --expert 600 --random 2500 --out data/contact
    python training/make_contact_dataset.py --expert 4 --random 4 --out /tmp/contact_smoke   # a quick check

Writes ``<out>/pusht_contact_expert/`` and ``<out>/pusht_contact_random/``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

ENV_ID = "ModoPushTContact-v0"
MAX_STEPS = {"expert": 300, "random": 200}  # as the Push-T datasets


def _one(args: tuple[int, str, int, str]) -> dict:
    from modo_sim.data import collect_episode

    seed, policy, max_steps, out_dir = args
    _, st = collect_episode(seed, policy=policy, max_steps=max_steps, out_dir=out_dir, env_id=ENV_ID)
    return {"seed": st.seed, "steps": st.steps, "success": st.success, "final_coverage": st.final_coverage,
            "contact_fraction": st.contact_fraction}


def write_split(policy: str, episodes: int, first_seed: int, out: Path, workers: int) -> dict:
    """Write ``episodes`` episodes of ``policy`` from ``first_seed`` into ``out`` and return the metadata."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, policy, MAX_STEPS[policy], str(out)) for s in range(first_seed, first_seed + episodes)]
    if workers > 1 and episodes > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_one, jobs)
    else:
        rows = [_one(j) for j in jobs]
    meta = {
        "dataset": f"{ENV_ID} {policy} episodes",
        "env_id": ENV_ID,
        "policy": policy,
        "episodes": episodes,
        "first_seed": first_seed,
        "max_steps": MAX_STEPS[policy],
        "format": "one .npz per episode: rgb (T+1,128,128,3) uint8, state (T+1,11), action (T,2), reward (T,), "
                  "coverage (T,), success (), seed (); 1,000 episodes per chunk_XXX folder",
        "success_rate": float(np.mean([r["success"] for r in rows])) if rows else None,
        "mean_final_coverage": float(np.mean([r["final_coverage"] for r in rows])) if rows else None,
        "mean_contact_fraction": float(np.mean([r["contact_fraction"] for r in rows])) if rows else None,
        "episode_stats": rows,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--expert", type=int, default=600, help="Number of scripted-expert episodes.")
    p.add_argument("--random", type=int, default=2500, help="Number of random-interaction episodes.")
    p.add_argument("--first-seed", type=int, default=0, help="Seed of the first episode of each split.")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=Path("data/contact"))
    a = p.parse_args()
    for policy, n in (("expert", a.expert), ("random", a.random)):
        if n <= 0:
            continue
        meta = write_split(policy, n, a.first_seed, a.out / f"pusht_contact_{policy}", a.workers)
        print(f"{policy:6s} {n} episodes -> {a.out / f'pusht_contact_{policy}'}  success {meta['success_rate']:.2f}  "
              f"mean final coverage {meta['mean_final_coverage']:.3f}  contact fraction {meta['mean_contact_fraction']:.3f}")


if __name__ == "__main__":
    main()
