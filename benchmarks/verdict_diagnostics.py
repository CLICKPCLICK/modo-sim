"""Where do a world model's wrong verdicts come from, how certain is kappa, and what does MMRV guarantee?

For each Fidelity result file with per-start-state coverages this reports:

- near-miss analysis of false fails (physics passes, model fails): quantiles of the imagined final coverage,
  the share below 0.8 ("clean" failures, the kind Zhao et al. 2026 find on a real robot) and the share at
  0.9 or more ("near misses"), and how high the model's coverage reaches on episodes that pass in physics;
- a 95% bootstrap interval for kappa, resampling start states (the same starts for every policy);
- deployment regret next to the worst case that the published MMRV allows (Viola 2026, Prop. 2: at most
  K * MMRV / 2 for one task when the top score is unique, K * MMRV otherwise).

    python benchmarks/verdict_diagnostics.py research/results/push_t/fidelity_*run79*.json \\
        --out research/results/analysis/verdict_diagnostics.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modo_sim.bench.fidelity import SUCCESS_COVERAGE, mmrv
from modo_sim.bench.metrics import percentile_ci
from modo_sim.bench.verdicts import deployment_regret, verdict_agreement


def diagnose(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict | None:
    key_g, key_w = "gt_final_coverage_per_seed", "wm_final_coverage_per_seed"
    if not rows or any(key_g not in r or key_w not in r for r in rows):
        return None
    G = np.array([r[key_g] for r in rows], dtype=float)  # (policies, starts)
    W = np.array([r[key_w] for r in rows], dtype=float)
    if G.shape != W.shape:
        return None
    gp, wp = G >= SUCCESS_COVERAGE, W >= SUCCESS_COVERAGE
    ff = gp & ~wp
    out: dict = {"n_policies": int(G.shape[0]), "n_starts": int(G.shape[1]), "n_false_fail": int(ff.sum())}
    if ff.any():
        q = np.quantile(W[ff], [0.1, 0.25, 0.5, 0.75, 0.9])
        out["false_fail_wm_coverage_q10_25_50_75_90"] = [float(x) for x in q]
        out["false_fail_clean_share_wm_below_0.8"] = float(np.mean(W[ff] < 0.8))
        out["false_fail_near_miss_share_wm_0.9_plus"] = float(np.mean(W[ff] >= 0.9))
    if gp.any():
        out["true_pass_wm_coverage_median"] = float(np.median(W[gp]))
        out["true_pass_wm_coverage_q90"] = float(np.quantile(W[gp], 0.9))
        out["true_pass_gt_coverage_median"] = float(np.median(G[gp]))
    v = verdict_agreement(gp.ravel(), wp.ravel())
    out["kappa"] = v["kappa"]
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, G.shape[1], G.shape[1])
        k = verdict_agreement(gp[:, idx].ravel(), wp[:, idx].ravel())["kappa"]
        if k is not None:
            ks.append(k)
    out["kappa_ci95"] = percentile_ci(ks) if ks else None
    out["kappa_n_dropped"] = n_boot - len(ks)
    gm, wm = G.mean(1), W.mean(1)
    m = mmrv(gm, wm)
    K = len(gm)
    unique_top = int(np.sum(wm == wm.max())) == 1
    out["mmrv"] = float(m)
    out["deployment_regret"] = deployment_regret(gm, wm)["regret"]
    out["mmrv_regret_bound"] = float(min(1.0, K * m / 2 if unique_top else K * m))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    results = []
    for f in a.files:
        d = json.loads(f.read_text())
        if not isinstance(d, dict) or "policies" not in d:
            continue
        r = diagnose(d["policies"], a.n_boot)
        if r is None:
            continue
        results.append({"file": str(f), "protocol": d["summary"].get("protocol"), **r})
        q = r.get("false_fail_wm_coverage_q10_25_50_75_90")
        print(f"{f.name[:60]:60s} kappa {r['kappa']:.2f} {np.round(r['kappa_ci95'], 2)}  FF {r['n_false_fail']:4d}"
              f"  FF median wm {q[2] if q else float('nan'):.2f}  clean {r.get('false_fail_clean_share_wm_below_0.8', float('nan')):.2f}"
              f"  regret {r['deployment_regret']:.3f} <= {r['mmrv_regret_bound']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(results, indent=2))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
