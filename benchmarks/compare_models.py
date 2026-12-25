# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Compare two world models scored on the same policies and start states.

    python benchmarks/compare_models.py A.json B.json [--core] [--metric spearman]

Both files must come from the Fidelity Benchmark with the same policies, start states and physics: their
true per-start-state scores must match. Start states are resampled together for both models (a paired
bootstrap, ``modo_sim.bench.metrics.p_better``). The output gives the probability that A ranks the pool
more like physics than B, the mean difference of the metric with its 95% interval, and an approximate
minimum detectable difference: 2.8 bootstrap standard deviations of the difference (a two-sided test at
5% with 80% power), so smaller real differences are unlikely to be seen with this many start states.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import (  # noqa: E402
    TRIVIAL_POLICIES, kendall_tau_b, mmrv, p_better, pairwise_agreement, spearman,
)

METRICS = {"spearman": spearman, "kendall": kendall_tau_b, "pairwise": pairwise_agreement,
           "neg_mmrv": lambda g, w: -mmrv(g, w)}  # MMRV is lower-is-better, so it is negated


def per_seed(path: Path, core: bool) -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = json.loads(Path(path).read_text())["policies"]
    rows = [r for r in rows if not (core and r["policy"] in TRIVIAL_POLICIES)]
    rows.sort(key=lambda r: r["policy"])
    names = [r["policy"] for r in rows]
    gt = np.array([r["gt_final_coverage_per_seed"] for r in rows], float)
    wm = np.array([r["wm_final_coverage_per_seed"] for r in rows], float)
    return names, gt, wm


def compare(path_a, path_b, core: bool = False, metric: str = "spearman", n_boot: int = 2000, seed: int = 0,
            tol: float = 1e-9) -> dict:
    na, ga, wa = per_seed(path_a, core)
    nb, gb, wb = per_seed(path_b, core)
    if na != nb:
        raise ValueError(f"different policies: {sorted(set(na) ^ set(nb))}")
    if ga.shape != gb.shape or not np.allclose(ga, gb, atol=tol):
        raise ValueError("the true scores differ: the files do not share start states, horizon or physics")
    fn = METRICS[metric]
    res = p_better(ga, wa, wb, n_boot=n_boot, seed=seed, metric=fn)
    sd = (res["ci95"][1] - res["ci95"][0]) / (2 * 1.96)
    g = ga.mean(1)
    return {"a": str(path_a), "b": str(path_b), "metric": metric, "core": core, "policies": na,
            "start_states": int(ga.shape[1]), "metric_a": float(fn(g, wa.mean(1))), "metric_b": float(fn(g, wb.mean(1))),
            "p_a_better": res["p"], "diff_mean": res["diff"], "diff_ci95": res["ci95"],
            "min_detectable_diff": float(2.8 * sd), "n_boot_used": res["n_used"]}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--core", action="store_true", help="Leave out the trivial random and hold policies.")
    p.add_argument("--metric", choices=sorted(METRICS), default="spearman")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Also write the result as JSON.")
    a = p.parse_args(argv)
    r = compare(a.a, a.b, a.core, a.metric, a.bootstrap, a.seed)
    print(f"{r['metric']}{' (core)' if r['core'] else ''} on {len(r['policies'])} policies, {r['start_states']} start states")
    print(f"  A {r['metric_a']:.3f}   B {r['metric_b']:.3f}")
    print(f"  P(A ranks better) {r['p_a_better']:.3f}   A - B {r['diff_mean']:+.3f} "
          f"[{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}]   minimum detectable difference {r['min_detectable_diff']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
