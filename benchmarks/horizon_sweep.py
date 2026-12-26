"""Horizon sweep: how ranking and verdict agreement change with the episode length.

The benchmark scores every episode at one horizon (150 steps). Longer episodes give a world model more time to
drift, and shorter ones may end before policies separate. This script runs ``run_benchmark`` for several
horizons on one policy pool and one set of start states. A ground-truth cache folder (``--gt-cache``) is
shared between runs: the cache key includes the horizon, so each horizon simulates its physics once and reuses
it on later calls. It writes Spearman, core Spearman (trivial anchors left out), MMRV, mean gap and episode
kappa against horizon to one JSON.

    python benchmarks/horizon_sweep.py --world-model oracle --expert-eps 0 0.25 0.5 --horizons 50 100 150 300 \\
        --seeds 30 --gt-cache gt_cache --out horizon_sweep.json

Output JSON::

    {"world_model": str, "env_id": str, "seeds": int, "first_seed": int, "protocol": str,
     "policies": [names], "command": str,
     "horizons": [{"horizon": int, "spearman", "core_spearman", "mmrv", "mean_abs_gap", "kappa",
                   "false_pass_rate", "false_fail_rate": float|None}, ...]}

The policy options are those of ``benchmarks/fidelity.py`` (``--policies``, ``--bc-policies``,
``--expert-eps``, ``--cem-eps``, ``--chase-eps``, ``--no-references``). Start states default to the dev range
(200000 on), and the locked test range is refused.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modo_sim.bench.splits import TEST_FIRST_SEED


def sweep(world_model: str, horizons, seeds: int = 30, first_seed: int = 200_000, protocol: str = "1.0",
          env_id: str = "ModoPushT-v0", gt_cache: str | Path | None = None, workers: int = 1, batch: bool = False,
          **pool) -> dict:
    """Run the benchmark once per horizon and collect the summary metrics."""
    from modo_sim.bench.fidelity import run_benchmark

    if first_seed >= TEST_FIRST_SEED or first_seed + seeds > TEST_FIRST_SEED:
        raise ValueError(f"start states from {first_seed} reach the locked test range ({TEST_FIRST_SEED} on)")
    rows, names = [], None
    for h in horizons:
        r = run_benchmark(world_model, seeds=seeds, first_seed=first_seed, horizon=int(h), protocol=protocol,
                          env_id=env_id, gt_cache=gt_cache, workers=workers, batch=batch, bootstrap=0, **pool)
        s, v = r["summary"], r["summary"].get("verdicts") or {}
        names = [p["policy"] for p in r["policies"]]
        rows.append({"horizon": int(h), "spearman": s["spearman"], "core_spearman": s["core"]["spearman"],
                     "mmrv": s["mmrv"], "mean_abs_gap": s["mean_abs_gap"], "kappa": v.get("kappa"),
                     "false_pass_rate": v.get("false_pass_rate"), "false_fail_rate": v.get("false_fail_rate")})
    return {"world_model": world_model, "env_id": env_id, "seeds": int(seeds), "first_seed": int(first_seed),
            "protocol": protocol, "policies": names, "command": " ".join(sys.argv), "horizons": rows}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True)
    p.add_argument("--horizons", type=int, nargs="+", default=[50, 100, 150, 300])
    p.add_argument("--policies", nargs="*", default=[])
    p.add_argument("--bc-policies", nargs="*", default=[])
    p.add_argument("--expert-eps", type=float, nargs="*", default=[])
    p.add_argument("--cem-eps", type=float, nargs="*", default=[])
    p.add_argument("--chase-eps", type=float, nargs="*", default=[])
    p.add_argument("--no-references", action="store_true", help="Leave out the random and hold policies.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--protocol", default="1.0")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--gt-cache", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = sweep(a.world_model, a.horizons, a.seeds, a.first_seed, a.protocol, a.env_id, a.gt_cache, a.workers,
                a.batch, policies=a.policies, bc_policies=a.bc_policies, expert_eps=a.expert_eps, cem_eps=a.cem_eps,
                chase_eps=a.chase_eps, references=not a.no_references)
    f = lambda v: "   -  " if v is None else f"{v:6.3f}"  # noqa: E731
    print(" horizon  Spearman  core  MMRV   gap    kappa")
    for r in res["horizons"]:
        print(f" {r['horizon']:7d}  {f(r['spearman'])} {f(r['core_spearman'])} {f(r['mmrv'])} {f(r['mean_abs_gap'])} "
              f"{f(r['kappa'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
