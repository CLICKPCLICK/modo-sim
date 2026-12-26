"""Verdict abstention: give an episode verdict only where several world-model seeds agree.

A world model can rank policies well while its single-episode verdicts (pass or fail at final coverage 0.95)
are weak. With result files of several seeds of one world model on the same policies and start states, this
script answers an episode only when every seed calls it the same way with a margin. A seed calls an episode a
pass when its imagined final coverage is at least ``threshold + margin`` and a fail when it is below
``threshold - margin``. Anything in between is undecided. An episode is answered when all seeds call it, and
all call it the same way. Otherwise the tool abstains. Margin 0 means plain agreement of the seeds' verdicts.
The physics verdict (coverage >= 0.95) is fixed.

    python benchmarks/verdict_abstention.py SEED0.json SEED1.json [SEED2.json ...] \\
        --margins 0 0.02 0.05 0.1 --out abstention.json

Output JSON::

    {"files": [...], "threshold": 0.95, "n_episodes": int,
     "margins": [{"margin": m, "coverage": share of episodes answered, "n_answered": int,
                  "answered_pass": int, "answered_fail": int,
                  "agreement", "kappa", "false_pass_rate", "false_fail_rate": on the answered episodes
                  (None when undefined), "gt_pass_rate_answered": physics pass rate of the answered episodes},
                 ...],
     "single_seed": [{"file": ..., "kappa": ..., "false_pass_rate": ..., "false_fail_rate": ...}, ...]}

``single_seed`` is each file's own verdict agreement on all episodes, the baseline that abstention trades
coverage against. The files must hold the same policies in the same order, the same start states
(``summary.seeds`` and ``summary.first_seed``) and the same physics coverage.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import SUCCESS_COVERAGE
from modo_sim.bench.verdicts import verdict_agreement

DEFAULT_MARGINS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
KEYS = ("agreement", "kappa", "false_pass_rate", "false_fail_rate")


def load(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """Policy names, physics and imagined final coverage (policies x start states), and the summary."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["policies"]
    names = [r["policy"] for r in rows]
    G = np.array([r["gt_final_coverage_per_seed"] for r in rows], dtype=float)
    W = np.array([r["wm_final_coverage_per_seed"] for r in rows], dtype=float)
    return names, G, W, d["summary"]


def check_same_episodes(loaded: list[tuple], paths: list[str]) -> None:
    """Raise ValueError unless every file holds the same policies, start states and physics coverage."""
    names0, G0, _, s0 = loaded[0]
    for (names, G, _, s), p in zip(loaded[1:], paths[1:]):
        if names != names0:
            raise ValueError(f"{p}: policies differ from {paths[0]}")
        if (s.get("seeds"), s.get("first_seed")) != (s0.get("seeds"), s0.get("first_seed")):
            raise ValueError(f"{p}: start states differ from {paths[0]}")
        if G.shape != G0.shape or not np.allclose(G, G0, atol=1e-9):
            raise ValueError(f"{p}: physics coverage differs from {paths[0]} (not the same episodes)")


def abstain(gt: np.ndarray, wms: np.ndarray, threshold: float = SUCCESS_COVERAGE,
            margin: float = 0.0) -> dict:
    """Verdict metrics on the episodes all seeds call the same way.

    ``gt``: physics final coverage, any shape; ``wms``: imagined final coverage with one leading axis per seed.
    """
    gt = np.asarray(gt, float).ravel()
    W = np.asarray(wms, float).reshape(len(wms), -1)
    calls_pass = W >= threshold + margin
    calls_fail = W < threshold - margin
    answered = (calls_pass.all(0) | calls_fail.all(0))
    wm_pass = calls_pass.all(0)
    gt_pass = gt >= threshold
    out = {"margin": float(margin), "coverage": float(answered.mean()), "n_answered": int(answered.sum()),
           "answered_pass": int((answered & wm_pass).sum()), "answered_fail": int((answered & ~wm_pass).sum())}
    if answered.any():
        v = verdict_agreement(gt_pass[answered], wm_pass[answered])
        out |= {k: v[k] for k in KEYS} | {"gt_pass_rate_answered": float(gt_pass[answered].mean())}
    else:
        out |= {k: None for k in KEYS} | {"gt_pass_rate_answered": None}
    return out


def analyse(paths: list[str], margins=DEFAULT_MARGINS, threshold: float = SUCCESS_COVERAGE) -> dict:
    """The output JSON described in the module docstring."""
    if len(paths) < 2:
        raise ValueError("need result files of at least two world-model seeds")
    loaded = [load(p) for p in paths]
    check_same_episodes(loaded, paths)
    G = loaded[0][1]
    Ws = np.stack([w for _, _, w, _ in loaded])
    single = []
    for p, (_, _, W, _) in zip(paths, loaded):
        v = verdict_agreement(G.ravel() >= threshold, W.ravel() >= threshold)
        single.append({"file": str(p)} | {k: v[k] for k in KEYS})
    return {"files": [str(p) for p in paths], "threshold": float(threshold), "n_episodes": int(G.size),
            "margins": [abstain(G, Ws, threshold, m) for m in margins], "single_seed": single}


def _f(v) -> str:
    return "  -  " if v is None else f"{v:5.2f}"


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", nargs="+", help="Result JSON files, one per world-model seed.")
    p.add_argument("--margins", type=float, nargs="+", default=list(DEFAULT_MARGINS))
    p.add_argument("--threshold", type=float, default=SUCCESS_COVERAGE,
                   help="Imagined-coverage threshold for a pass call (physics always uses 0.95).")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    try:
        res = analyse(a.results, a.margins, a.threshold)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{res['n_episodes']} episodes, {len(a.results)} seeds, threshold {res['threshold']}")
    for s in res["single_seed"]:
        print(f"  single seed  kappa {_f(s['kappa'])}  false pass {_f(s['false_pass_rate'])}  "
              f"false fail {_f(s['false_fail_rate'])}  {Path(s['file']).name}")
    print(" margin  answered   kappa  false pass  false fail")
    for m in res["margins"]:
        print(f" {m['margin']:6.3f}  {m['coverage']:8.2f}   {_f(m['kappa'])}  {_f(m['false_pass_rate'])}       "
              f"{_f(m['false_fail_rate'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
