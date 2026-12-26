# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physics-episode equivalent (PEE) of every stored result file with per-start-state scores (no rollouts).

The PEE is the number of physics episodes per policy whose ranking matches the world model's
(``modo_sim.bench.metrics.physics_episode_equivalent``), on the core pool (``random`` and ``hold`` left out).
Push tasks use final coverage; pick-and-place uses success.

    python benchmarks/physics_episode_equivalent.py --out research/results/analysis/physics_episode_equivalent.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import TRIVIAL_POLICIES, physics_episode_equivalent

ROOT = Path(__file__).resolve().parents[1]
KEYS = (("gt_final_coverage_per_seed", "wm_final_coverage_per_seed"), ("gt_success_per_seed", "wm_success_per_seed"))


def pee_of_file(path: Path, n_rep: int) -> dict | None:
    """PEE of one result file, or None when it has no per-start-state scores or too few core policies."""
    d = json.loads(path.read_text())
    rows = d.get("policies") if isinstance(d, dict) else None
    if not rows:
        return None
    for gk, wk in KEYS:
        if all(gk in r and wk in r for r in rows):
            break
    else:
        return None
    kept = [r for r in rows if r["policy"] not in TRIVIAL_POLICIES]
    G = np.array([r[gk] for r in kept], float)
    W = np.array([r[wk] for r in kept], float)
    if len(kept) < 3 or G.shape[1] < 8 or np.all(W == W[:, :1]):
        return None
    r = physics_episode_equivalent(G, W, n_rep=n_rep, n_boot=100)
    return {"pee": r["pee"], "pee_lower_bound": r["pee_lower_bound"], "wm_spearman_half": round(r["wm_metric"], 4),
            "physics_spearman_half": round(r["physics_curve"][-1], 4), "pee_ci95": r["pee_ci95"],
            "crossing_probability": round(r["crossing_probability"], 4), "n_core_policies": len(kept),
            "n_start_states": int(G.shape[1]), "score": gk.replace("gt_", "").replace("_per_seed", "")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=ROOT / "research" / "results")
    p.add_argument("--n-rep", type=int, default=300)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = {}
    for f in sorted(a.results.glob("*/fidelity_*.json")):
        if "frozen" in f.name:
            continue
        r = pee_of_file(f, a.n_rep)
        if r is not None:
            out[str(f.relative_to(a.results))] = r
            print(f"{f.name[:78]:78s} PEE {r['pee'] if r['pee'] is not None else '>' + str(r['pee_lower_bound'])}")
    doc = {"description": "Physics-episode equivalent of each stored result file: split the start states in two "
                          "random halves; truth = mean physics score on half A; the world model scores all of half B; "
                          "PEE = the smallest number of physics episodes from half B whose average Spearman to the "
                          "truth reaches the world model's. Core pool (random and hold left out). None = beyond "
                          "pee_lower_bound. pee_ci95: 2.5th-97.5th percentile of the PEE over 100 start-state resamples (50 repetitions each; a "
                          "bound is None when it lies beyond half the start states); crossing_probability: share of "
                          "resamples whose PEE is defined.", "n_rep": a.n_rep, "files": out}
    if a.out:
        a.out.write_text(json.dumps(doc, indent=1))
        print(f"wrote {a.out} ({len(out)} files)")


if __name__ == "__main__":
    main()
