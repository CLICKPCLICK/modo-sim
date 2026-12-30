"""Can a per-model pass threshold, fitted on dev start states, repair a world model's episode verdicts?

A world model's imagined final coverage is often a little below the physics coverage on episodes that pass in
physics, so at the task's own threshold (0.95) it calls many of them failures. This script keeps the physics
rule fixed (pass = final coverage >= 0.95), fits a separate threshold on the model's imagined coverage by
maximising Cohen's kappa on a dev result file, and then applies that threshold unchanged to a result file of the
same model and policies on held-out (locked test) start states.

    python benchmarks/verdict_calibration.py \\
        --pair research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json \\
               research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json \\
        --out research/results/analysis/verdict_threshold_calibration.json

Each ``--pair`` is DEV TEST. The two files must hold the same policies in the same order.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import SUCCESS_COVERAGE, percentile_ci
from modo_sim.bench.verdicts import verdict_agreement

ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)


def load(path: str) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    d = json.loads(Path(path).read_text())
    rows = d["policies"]
    names = [r["policy"] for r in rows]
    G = np.array([r["gt_final_coverage_per_seed"] for r in rows], dtype=float)
    W = np.array([r["wm_final_coverage_per_seed"] for r in rows], dtype=float)
    return names, G, W, d["summary"]


def verdicts(G: np.ndarray, W: np.ndarray, tau: float) -> dict:
    v = verdict_agreement(G >= SUCCESS_COVERAGE, W >= tau)
    return {k: v[k] for k in ("kappa", "agreement", "false_pass_rate", "false_fail_rate", "pass_rate_bias")}


def fit_threshold(G: np.ndarray, W: np.ndarray) -> float:
    """The grid threshold with the highest kappa; ties go to the threshold closest to 0.95."""
    best, best_k = SUCCESS_COVERAGE, -np.inf
    for tau in sorted(GRID, key=lambda t: abs(t - SUCCESS_COVERAGE)):
        k = verdicts(G, W, tau)["kappa"]
        if k is not None and k > best_k + 1e-12:
            best, best_k = float(tau), k
    return best


def kappa_ci(G: np.ndarray, W: np.ndarray, tau: float, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for kappa by resampling start states (the same starts for every policy)."""
    rng = np.random.default_rng(seed)
    n = G.shape[1]
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        k = verdicts(G[:, idx], W[:, idx], tau)["kappa"]
        if k is not None:
            ks.append(k)
    ci = percentile_ci(ks)
    assert ci is not None
    return ci


def calibrate(dev: str, test: str) -> dict:
    n_dev, Gd, Wd, sd = load(dev)
    n_test, Gt, Wt, st = load(test)
    if n_dev != n_test:
        raise ValueError(f"policies differ between {dev} and {test}")
    tau = fit_threshold(Gd, Wd)
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else p  # noqa: E731
    return {
        "dev_file": rel(dev), "test_file": rel(test),
        "dev_first_seed": sd.get("first_seed"), "test_first_seed": st.get("first_seed"),
        "n_policies": len(n_dev), "n_dev_starts": int(Gd.shape[1]), "n_test_starts": int(Gt.shape[1]),
        "physics_threshold": SUCCESS_COVERAGE, "fitted_model_threshold": tau,
        "dev_at_0.95": verdicts(Gd, Wd, SUCCESS_COVERAGE), "dev_at_fitted": verdicts(Gd, Wd, tau),
        "test_at_0.95": verdicts(Gt, Wt, SUCCESS_COVERAGE), "test_at_fitted": verdicts(Gt, Wt, tau),
        "test_kappa_ci95_at_0.95": kappa_ci(Gt, Wt, SUCCESS_COVERAGE),
        "test_kappa_ci95_at_fitted": kappa_ci(Gt, Wt, tau),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("DEV", "TEST"))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = [calibrate(d, t) for d, t in a.pair]
    for r in res:
        print(f"{Path(r['test_file']).name}: threshold {r['fitted_model_threshold']:.2f}; test kappa "
              f"{r['test_at_0.95']['kappa']:.2f} -> {r['test_at_fitted']['kappa']:.2f}, false-fail "
              f"{r['test_at_0.95']['false_fail_rate']:.2f} -> {r['test_at_fitted']['false_fail_rate']:.2f}, "
              f"false-pass {r['test_at_0.95']['false_pass_rate']:.2f} -> {r['test_at_fitted']['false_pass_rate']:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"grid": [float(x) for x in GRID], "pairs": res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
