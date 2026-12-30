"""Policy-family generalisation: does a world model rank policies well within, across and without each family?

Family bias is usually measured on a whole pool. This script asks, from one existing result file, how well
the world model ranks:

* **within** each family: Spearman over that family's policies only (a family needs at least 3 policies);
* **across** families: Spearman over the families' mean coverage (needs at least 3 families);
* **leave one family out**: Spearman over every policy not in that family, and Spearman over the full pool,
  for comparison. A large gap between the two shows that the family drives the pool's score.

Each value has a 95% bootstrap interval: start states are resampled with replacement, jointly for all
policies. Families come from policy names: ``dp_`` diffusion, ``bc_`` behaviour cloning, ``expert`` planner,
``sched`` scheduled-noise planner, ``mpc`` shooting MPC, ``cem`` and ``chase`` held-out planners. ``random``
and ``hold`` form the reference family, which is left out of the analysis unless ``--keep-references`` is
given. No new rollouts are needed.

    python benchmarks/family_holdout.py RESULT.json --resamples 2000 --out family_holdout.json

Output JSON::

    {"file": path, "resamples": int, "seed": int, "families": {name: [policies]},
     "pool": {"value", "lo", "hi"},
     "within": {family: {"value", "lo", "hi", "n_policies"}},
     "across": {"value", "lo", "hi", "n_families"} | null,
     "leave_one_out": {family: {"value", "lo", "hi", "n_policies"}}}

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import spearman

PREFIXES = (("dp_", "diffusion"), ("bc_", "bc"), ("expert", "planner"), ("sched", "scheduled"), ("mpc", "mpc"),
            ("cem", "cem"), ("chase", "chase"))


def family(policy: str) -> str:
    """Family of a policy name (``reference`` for random, hold and unknown names)."""
    return next((f for p, f in PREFIXES if policy.startswith(p)), "reference")


def _interval(fn, G, W, idxs) -> dict:
    vals = np.array([fn(G[:, i], W[:, i]) for i in idxs])
    vals = vals[np.isfinite(vals)]
    point = fn(G, W)
    if not vals.size:
        return {"value": point, "lo": None, "hi": None}
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"value": point, "lo": float(lo), "hi": float(hi)}


def analyse(names: list[str], G: np.ndarray, W: np.ndarray, resamples: int = 2000, seed: int = 0,
            keep_references: bool = False) -> dict:
    """``G``, ``W``: (policies x start states) physics and imagined final coverage."""
    fams: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        f = family(n)
        if f != "reference" or keep_references:
            fams.setdefault(f, []).append(i)
    rng = np.random.default_rng(seed)
    n = G.shape[1]
    idxs = [rng.integers(0, n, n) for _ in range(resamples)]
    keep = sorted(i for v in fams.values() for i in v)

    def sp(rows):
        return lambda g, w: spearman(g[rows].mean(1), w[rows].mean(1))

    def across(g, w):
        return spearman([g[v].mean() for v in fams.values()], [w[v].mean() for v in fams.values()])

    out = {"resamples": int(resamples), "seed": int(seed),
           "families": {f: [names[i] for i in v] for f, v in fams.items()},
           "pool": _interval(sp(keep), G, W, idxs), "within": {}, "leave_one_out": {}, "across": None}
    for f, v in fams.items():
        if len(v) >= 3:
            out["within"][f] = _interval(sp(v), G, W, idxs) | {"n_policies": len(v)}
        rest = [i for i in keep if i not in v]
        if len(rest) >= 3:
            out["leave_one_out"][f] = _interval(sp(rest), G, W, idxs) | {"n_policies": len(rest)}
    if len(fams) >= 3:
        out["across"] = _interval(across, G, W, idxs) | {"n_families": len(fams)}
    return out


def load(path: str | Path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["policies"]
    return ([r["policy"] for r in rows], np.array([r["gt_final_coverage_per_seed"] for r in rows], float),
            np.array([r["wm_final_coverage_per_seed"] for r in rows], float))


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-references", action="store_true", help="Treat random and hold as a family.")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = {"file": a.result} | analyse(*load(a.result), a.resamples, a.seed, a.keep_references)
    f = lambda d: f"{d['value']:6.3f} [{d['lo']:6.3f}, {d['hi']:6.3f}]" if d["lo"] is not None else f"{d['value']:6.3f}"  # noqa: E731
    print(f"families: {', '.join(f'{k} ({len(v)})' for k, v in res['families'].items())}")
    print(f"pool                  Spearman {f(res['pool'])}")
    if res["across"]:
        print(f"across families       Spearman {f(res['across'])}")
    for k, d in res["within"].items():
        print(f"within {k:14s} Spearman {f(d)}")
    for k, d in res["leave_one_out"].items():
        print(f"without {k:13s} Spearman {f(d)}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
