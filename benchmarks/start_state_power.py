"""How many start states are enough? Subsample a result file's start states and watch the metrics spread.

For a result file with many start states, draw ``k`` start states without replacement (the same ones for every
policy) many times, for each ``k`` from 5 up to all of them. In each draw, recompute Spearman and MMRV from the
policies' mean final coverage and Cohen's kappa of the episode verdicts (pass = final coverage >= 0.95). The
spread of each metric across draws shows how much a k-start-state result would move. The smallest ``k`` whose
95% Spearman interval is narrower than ``--width`` is reported. No new rollouts are needed. The same
``--seed`` gives the same output.

    python benchmarks/start_state_power.py RESULT.json --draws 1000 --width 0.2 --out power.json

Output JSON::

    {"file": path, "n_start_states": int, "n_policies": int, "draws": int, "seed": int, "width": float,
     "full": {"spearman": float, "mmrv": float, "kappa": float|None},
     "by_k": [{"k": int, "spearman": {"mean", "lo", "hi", "width"}, "mmrv": {...}, "kappa": {...}}, ...],
     "smallest_k_spearman_width": int|None}

``lo`` and ``hi`` are the 2.5% and 97.5% quantiles over the draws (NaN draws, such as a constant ranking,
are left out). With ``k`` equal to all start states every draw is the full file, so the width is 0.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import SUCCESS_COVERAGE, mmrv, spearman
from modo_sim.bench.verdicts import verdict_agreement


def load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Physics and imagined final coverage, (policies x start states)."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["policies"]
    return (np.array([r["gt_final_coverage_per_seed"] for r in rows], float),
            np.array([r["wm_final_coverage_per_seed"] for r in rows], float))


def metrics(G: np.ndarray, W: np.ndarray, threshold: float = SUCCESS_COVERAGE) -> dict:
    """Spearman and MMRV of the policy means, and verdict kappa over all episodes."""
    g, w = G.mean(1), W.mean(1)
    k = verdict_agreement(G.ravel() >= threshold, W.ravel() >= threshold)["kappa"]
    return {"spearman": spearman(g, w), "mmrv": mmrv(g, w), "kappa": k}


def _spread(vals: list) -> dict:
    a = np.array([np.nan if v is None else v for v in vals], float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"mean": None, "lo": None, "hi": None, "width": None}
    lo, hi = np.quantile(a, [0.025, 0.975])
    return {"mean": float(a.mean()), "lo": float(lo), "hi": float(hi), "width": float(hi - lo)}


def default_ks(n: int) -> list[int]:
    ks = [k for k in (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200) if k < n]
    return ks + [n]


def power(G: np.ndarray, W: np.ndarray, ks=None, draws: int = 1000, seed: int = 0, width: float = 0.2) -> dict:
    """The output JSON of the module docstring (without ``file``)."""
    n = G.shape[1]
    ks = default_ks(n) if ks is None else sorted({int(k) for k in ks if 1 <= k <= n})
    rng = np.random.default_rng(seed)
    by_k = []
    for k in ks:
        ms = {"spearman": [], "mmrv": [], "kappa": []}
        for _ in range(draws if k < n else 1):
            idx = rng.choice(n, size=k, replace=False)
            m = metrics(G[:, idx], W[:, idx])
            for key in ms:
                ms[key].append(m[key])
        by_k.append({"k": k} | {key: _spread(v) for key, v in ms.items()})
    small = next((r["k"] for r in by_k if r["spearman"]["width"] is not None and r["spearman"]["width"] < width), None)
    return {"n_start_states": int(n), "n_policies": int(G.shape[0]), "draws": int(draws), "seed": int(seed),
            "width": float(width), "full": metrics(G, W), "by_k": by_k, "smallest_k_spearman_width": small}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("result", help="Result JSON with per-start-state coverage.")
    p.add_argument("--ks", type=int, nargs="*", default=None, help="Subsample sizes (default 5, 10, 15, ... all).")
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=float, default=0.2, help="Target width of the 95%% Spearman interval.")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    G, W = load(a.result)
    res = {"file": a.result} | power(G, W, a.ks, a.draws, a.seed, a.width)
    f = lambda d: "   -  " if d["mean"] is None else f"{d['mean']:5.2f} [{d['lo']:5.2f}, {d['hi']:5.2f}]"  # noqa: E731
    print(f"{res['n_policies']} policies, {res['n_start_states']} start states, {a.draws} draws per k")
    print("   k   Spearman              MMRV                  kappa")
    for r in res["by_k"]:
        print(f"{r['k']:4d}   {f(r['spearman'])}   {f(r['mmrv'])}   {f(r['kappa'])}")
    print(f"smallest k with a 95% Spearman interval narrower than {a.width}: {res['smallest_k_spearman_width']}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
