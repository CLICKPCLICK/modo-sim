# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PPI++ as a measured result (issue #376): how many physics episodes does a world model actually save?

The README's "saves at most about 30%" is an upper bound from the per-episode correlation. This script measures the
saving on the stored 80-start-state mixed-pool files, with the procedure fixed before looking at the result:

1. **Split.** Each repetition splits the start states at random into an estimation half A and a held-out half B.
   The physics mean on B is the truth the estimates are scored against; B is never used to estimate.
2. **Estimate** each policy's mean from A only:
   * *physics only*: the mean physics score on ``n`` random start states of A;
   * *PPI++*: ``metrics.ppi_mean`` with ``cross_fit=True`` (lambda fitted on one half of the pairs, applied to the
     other, then swapped), on the same ``n`` paired start states, with imagined scores on all of A.
   ``n`` is one of ``N_PAIRED`` = 5, 10, 20, chosen in advance.
3. **Score.** Mean squared error against the truth, averaged over policies. The physics-only error is also computed
   for every ``n'`` up to all of A. The *equivalent* physics-only ``n'`` is where that curve reaches PPI's error
   at ``n``; the **saving** is ``1 - n / n'`` (the share of physics episodes PPI does without at equal error;
   negative means PPI is worse). When no physics-only subset of A reaches PPI's error, the saving is reported as the
   lower bound ``1 - n / |A|`` and flagged.
4. **Ranking.** Spearman of the PPI means (and of the physics-only means) to the full physics ranking.

Intervals: the whole procedure is repeated on start states resampled with replacement (``N_BOOT`` times). No new
rollouts.

    python benchmarks/ppi_measured.py --out research/results/analysis/ppi_measured.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
N_PAIRED = (5, 10, 20)
REPS, N_BOOT, SEED = 1000, 200, 0
FILES = {
    "oracle_fd (79b)": "push_t/fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json",
    "mix20_s0 (79d)": "push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
    "mix20_s1 (79e)": "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json",
    "mix20_s2 (83d)": "push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json",
    "random_s0 (86a)": "push_t/fidelity_wm_big_random_s0_mixed_80seeds_v02_kaggle_run86a.json",
    "random_s1 (86b)": "push_t/fidelity_wm_big_random_s1_mixed_80seeds_v02_kaggle_run86b.json",
    "kit (89d)": "push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json",
}


def load(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    p = Path(path)
    rows = json.loads((p if p.exists() else RESULTS / p).read_text(encoding="utf-8"))["policies"]
    return ([r["policy"] for r in rows], np.array([r["gt_final_coverage_per_seed"] for r in rows], float),
            np.array([r["wm_final_coverage_per_seed"] for r in rows], float))


def _fit(g: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Variance-optimal lambda per row (as ``metrics.ppi_mean``): cov(g, w) / var(w), clipped to [0, 1]."""
    gm, wm = g - g.mean(-1, keepdims=True), w - w.mean(-1, keepdims=True)
    vw = (wm ** 2).sum(-1)
    cov = (gm * wm).sum(-1)
    return np.where(vw > 0, np.clip(np.divide(cov, vw, out=np.zeros_like(cov), where=vw > 0), 0.0, 1.0), 0.0)


def ppi_cross_fit(g: np.ndarray, w: np.ndarray, wa_mean: np.ndarray) -> np.ndarray:
    """``metrics.ppi_mean(g, w, wa, cross_fit=True)['estimate']`` for many rows at once (last axis = pairs)."""
    n = g.shape[-1]
    half = n // 2
    if n < 4:      # as ppi_mean: lambda fitted in-sample
        lam = _fit(g, w)
        return lam * wa_mean + (g - lam[..., None] * w).mean(-1)
    lam1, lam2 = _fit(g[..., :half], w[..., :half]), _fit(g[..., half:], w[..., half:])
    e1 = lam1 * wa_mean + (g[..., half:] - lam1[..., None] * w[..., half:]).mean(-1)   # fit on 1st half, use 2nd
    e2 = lam2 * wa_mean + (g[..., :half] - lam2[..., None] * w[..., :half]).mean(-1)
    return ((n - half) * e1 + half * e2) / n


def simulate(G: np.ndarray, W: np.ndarray, reps: int, rng: np.random.Generator,
             n_paired=N_PAIRED) -> dict:
    """One run of the procedure on these start states (policies x start states)."""
    P, S = G.shape
    A_size = S // 2
    perm = np.argsort(rng.random((reps, S)), axis=1)
    A, B = perm[:, :A_size], perm[:, A_size:]
    truth = G[:, B].mean(-1)                                     # (P, reps)
    # physics-only error for every n' (the first n' of A are a random subset, since A is a random permutation)
    gA = G[:, A]                                                  # (P, reps, A_size)
    cum = np.cumsum(gA, -1) / np.arange(1, A_size + 1)
    mse_phys = ((cum - truth[..., None]) ** 2).mean((0, 1))       # (A_size,), index n'-1
    wa_mean = W[:, A].mean(-1)                                    # (P, reps)
    out = {"mse_physics": mse_phys, "ppi": {}}
    full_rank = G.mean(1)
    for n in n_paired:
        est = ppi_cross_fit(gA[..., :n], W[:, A][..., :n], wa_mean)
        mse = float(((est - truth) ** 2).mean())
        sp_ppi = [spearman(full_rank, est[:, r]) for r in range(reps)]
        sp_phys = [spearman(full_rank, cum[:, r, n - 1]) for r in range(reps)]
        out["ppi"][n] = {"mse": mse, "equivalent_n": equivalent_n(mse_phys, mse),
                         "spearman_ppi": float(np.nanmean(sp_ppi)), "spearman_physics": float(np.nanmean(sp_phys))}
    return out


def equivalent_n(mse_phys: np.ndarray, target: float) -> float:
    """Physics-only sample size with the same error (linear interpolation); inf if no subset of A reaches it."""
    ns = np.arange(1, len(mse_phys) + 1, dtype=float)
    below = np.nonzero(mse_phys <= target)[0]
    if below.size == 0:
        return float("inf")
    i = int(below[0])
    if i == 0:
        return 1.0
    x0, x1, y0, y1 = ns[i - 1], ns[i], mse_phys[i - 1], mse_phys[i]
    return float(x0 + (y0 - target) / (y0 - y1) * (x1 - x0)) if y0 != y1 else float(x1)


def saving(n: int, n_eq: float, a_size: int) -> float:
    """``1 - n / n_eq``; when no physics-only subset of A matches PPI, ``1 - n / |A|``, a lower bound."""
    return 1.0 - n / (n_eq if np.isfinite(n_eq) else a_size)


def analyse_file(G: np.ndarray, W: np.ndarray, reps: int = REPS, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    point = simulate(G, W, reps, rng)
    S = G.shape[1]
    boot: dict[int, dict[str, list[float]]] = {n: {"saving": [], "spearman_ppi": [], "spearman_physics": []}
                                               for n in N_PAIRED}
    for _ in range(n_boot):
        idx = rng.integers(0, S, S)
        b = simulate(G[:, idx], W[:, idx], max(reps // 5, 50), rng)
        for n, v in b["ppi"].items():
            boot[n]["saving"].append(saving(n, v["equivalent_n"], S // 2))
            boot[n]["spearman_ppi"].append(v["spearman_ppi"])
            boot[n]["spearman_physics"].append(v["spearman_physics"])
    corr = float(np.mean([np.corrcoef(G[p], W[p])[0, 1] for p in range(len(G)) if G[p].std() and W[p].std()]))
    out = {"n_start_states": S, "estimation_half": S // 2, "per_episode_correlation_mean": corr, "n_paired": {}}
    for n, v in point["ppi"].items():
        ci = lambda xs: [float(np.nanpercentile(xs, 2.5)), float(np.nanpercentile(xs, 97.5))]  # noqa: E731
        neq = v["equivalent_n"]
        out["n_paired"][str(n)] = {
            "mse_ppi": v["mse"], "mse_physics_same_n": float(point["mse_physics"][n - 1]),
            "equivalent_physics_n": None if not np.isfinite(neq) else neq,
            "saving": saving(n, neq, S // 2), "saving_is_lower_bound": not np.isfinite(neq), "saving_ci95": ci(boot[n]["saving"]),
            "spearman_ppi": v["spearman_ppi"], "spearman_ppi_ci95": ci(boot[n]["spearman_ppi"]),
            "spearman_physics": v["spearman_physics"], "spearman_physics_ci95": ci(boot[n]["spearman_physics"])}
    return out


def analyse(files: dict[str, str] = FILES, reps: int = REPS, n_boot: int = N_BOOT, seed: int = SEED,
            log=print) -> dict:
    res = {"description": "Measured physics-episode saving of PPI++ (metrics.ppi_mean, cross-fitted lambda) on held-"
                          "out start states: each repetition splits the start states into an estimation half and a "
                          "held-out half whose physics mean is the truth; PPI (n paired + imagined on the estimation "
                          "half) and physics only are scored by mean squared error over policies; saving = 1 - n / "
                          "(physics-only n with the same error). Intervals: start states resampled with replacement.",
           "procedure": {"n_paired": list(N_PAIRED), "lambda": "cross-fitted (metrics.ppi_mean cross_fit=True)",
                         "split": "random halves", "repetitions": reps, "bootstrap": n_boot, "seed": seed},
           "files": {}}
    for label, f in files.items():
        _, G, W = load(f)
        r = analyse_file(G, W, reps, n_boot, seed)
        res["files"][label] = {"file": f, **r}
        msg = ", ".join(f"n={n}: saving {v['saving']:+.2f} [{v['saving_ci95'][0]:+.2f}, {v['saving_ci95'][1]:+.2f}]"
                        for n, v in r["n_paired"].items())
        log(f"{label:18s} {msg}")
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = analyse(FILES, a.reps, a.n_boot, a.seed)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
