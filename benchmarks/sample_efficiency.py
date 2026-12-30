# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World-model sample efficiency on CPU (issue #432): ranking and verdict fidelity against training data size.

For every data size (default 4: 100, 300, 1,000 and 3,000 episodes) and training seed, the sweep fits the small
CPU state model of ``modo_sim.neural.simple_dynamics`` (ridge or k-NN; numpy only, seconds to minutes) on a random
subset of that many episodes, then scores it with a standard Protocol 1.0 Fidelity run on a planner pool (the
scripted planner at graded noise, random and hold; no download). Each point is a folder with ``point.json``,
``model.npz`` and ``fidelity.json``, the layout ``benchmarks/plot_scaling.py`` also reads.

The sweep **resumes**: a point whose ``fidelity.json`` exists is skipped, and a fitted ``model.npz`` is reused,
so a stopped run (a 12 h session limit, say) continues where it stopped. The plot shows Spearman and verdict kappa
against data size with 95% intervals: start-state bootstrap intervals of each point, and the spread over training
seeds when there are several.

    python training/generate_dataset.py --policy random --episodes 3000 --out data/pusht_random
    python benchmarks/sample_efficiency.py --data data/pusht_random --out runs/sample_efficiency \\
        --sizes 100 300 1000 3000 --train-seeds 0 1 2 --seeds 30
    python benchmarks/sample_efficiency.py --out runs/sample_efficiency --plot-only
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement  # noqa: E402
from modo_sim.neural import simple_dynamics as sd  # noqa: E402

SPEC = "modo_sim.neural.simple_dynamics:SimpleDynamicsWM"
POOLS = {"quick": (0.0, 0.5), "mixed": (0.0, 0.25, 0.5, 0.75)}   # the planner tracks of modo-eval
DEFAULT_SIZES = (100, 300, 1000, 3000)


def point_name(size: int, train_seed: int) -> str:
    return f"n{size:06d}_s{train_seed}"


def fit_point(folder: Path, episodes: list, size: int, train_seed: int, model: str, features: str, k: int,
              alpha: float) -> Path:
    """Fit (or reuse) ``model.npz`` on ``size`` episodes drawn with ``train_seed``."""
    ck = folder / "model.npz"
    if ck.exists():
        return ck
    if size > len(episodes):
        raise ValueError(f"size {size} > {len(episodes)} episodes in the data")
    idx = np.sort(np.random.default_rng(train_seed).choice(len(episodes), size, replace=False))
    X, Y = sd.transitions([episodes[i] for i in idx], features)
    params = sd.fit(X, Y, model, features, alpha=alpha, k=k, seed=train_seed)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "model.tmp.npz"
    sd.save(params, tmp)
    os.replace(tmp, ck)
    return ck


def score_point(folder: Path, ck: Path, pool: str, seeds: int, first_seed: int, horizon: int, workers: int,
                bootstrap: int) -> dict:
    """Score ``ck`` with a Protocol 1.0 run on the planner pool; writes ``fidelity.json`` atomically."""
    from modo_sim.bench.fidelity import run_benchmark

    old = os.environ.get(sd.CKPT_ENV)
    os.environ[sd.CKPT_ENV] = str(ck)
    try:
        res = run_benchmark(SPEC, expert_eps=POOLS[pool], references=True, seeds=seeds, first_seed=first_seed,
                            horizon=horizon, protocol="1.0", workers=workers, bootstrap=bootstrap, verbose=False)
    finally:
        if old is None:
            os.environ.pop(sd.CKPT_ENV, None)
        else:
            os.environ[sd.CKPT_ENV] = old
    tmp = folder / "fidelity.tmp.json"
    tmp.write_text(json.dumps(res, indent=1, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(tmp, folder / "fidelity.json")
    return res


def point_scores(doc: dict, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Spearman and kappa of one result, with 95% start-state bootstrap intervals."""
    G = np.array([p["gt_final_coverage_per_seed"] for p in doc["policies"]], float)
    W = np.array([p["wm_final_coverage_per_seed"] for p in doc["policies"]], float)

    def both(idx):
        g, w = G[:, idx], W[:, idx]
        rho = spearman(g.mean(1), w.mean(1)) if np.ptp(g.mean(1)) > 0 and np.ptp(w.mean(1)) > 0 else float("nan")
        k = verdict_agreement((g >= SUCCESS_COVERAGE).ravel(), (w >= SUCCESS_COVERAGE).ravel())["kappa"]
        return rho, (float("nan") if k is None else k)

    rho, kap = both(np.arange(G.shape[1]))
    rng = np.random.default_rng(seed)
    bs = np.array([both(rng.integers(0, G.shape[1], G.shape[1])) for _ in range(n_boot)])

    def ci(col):
        v = bs[:, col][np.isfinite(bs[:, col])]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None

    return {"spearman": rho, "spearman_ci95": ci(0), "kappa": kap, "kappa_ci95": ci(1)}


def collect(out: Path, n_boot: int = 1000) -> dict[str, Any]:
    """Scored points under ``out`` and a per-size summary (mean over training seeds, and their spread)."""
    pts, pending = [], []
    for pj in sorted(out.glob("*/point.json")):
        p = json.loads(pj.read_text())
        fj = pj.parent / "fidelity.json"
        if not fj.exists():
            pending.append(pj.parent.name)
            continue
        pts.append({"name": pj.parent.name, **p, **point_scores(json.loads(fj.read_text()), n_boot)})
    sizes = sorted({p["train_episodes"] for p in pts})
    summary = []
    for n in sizes:
        row: dict[str, Any] = {"train_episodes": n}
        for key in ("spearman", "kappa"):
            v = np.array([p[key] for p in pts if p["train_episodes"] == n], float)
            v = v[np.isfinite(v)]
            row[key] = float(v.mean()) if len(v) else None
            row[key + "_seed_range"] = [float(v.min()), float(v.max())] if len(v) > 1 else None
            row["train_seeds"] = int(sum(p["train_episodes"] == n for p in pts))
        summary.append(row)
    return {"points": pts, "pending": pending, "by_size": summary}


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, label in ((axes[0], "spearman", "Spearman (ranking)"), (axes[1], "kappa", "Verdict kappa")):
        for p in res["points"]:
            if p[key] is None or not np.isfinite(p[key]):
                continue
            lo, hi = p[key + "_ci95"] or (p[key], p[key])
            ax.errorbar(p["train_episodes"], p[key], yerr=[[p[key] - lo], [hi - p[key]]], fmt="o", color="0.55",
                        ms=4, capsize=2, lw=0.8)
        rows = [r for r in res["by_size"] if r[key] is not None]
        ax.plot([r["train_episodes"] for r in rows], [r[key] for r in rows], "-", color="C0", lw=1.5,
                label="mean over training seeds")
        ax.set_xscale("log")
        ax.set_xlabel("training episodes (random play)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Points: one training seed, bars: 95% start-state bootstrap interval", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, help="folder from training/generate_dataset.py (random play)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    p.add_argument("--train-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--model", choices=sd.MODELS, default="knn")
    p.add_argument("--features", choices=sd.FEATURES, default="block")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--alpha", type=float, default=1e-3)
    p.add_argument("--pool", choices=sorted(POOLS), default="mixed")
    p.add_argument("--seeds", type=int, default=30, help="start states per point")
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--plot-only", action="store_true", help="collect and plot the points already scored")
    a = p.parse_args(argv)
    if not a.plot_only:
        if a.data is None:
            p.error("--data is needed unless --plot-only")
        episodes = sd.load_episodes(a.data)
        for size in a.sizes:
            for ts in a.train_seeds:
                folder = a.out / point_name(size, ts)
                if (folder / "fidelity.json").exists():
                    print(f"{folder.name}: done, skipped")
                    continue
                t0 = time.time()
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "point.json").write_text(json.dumps(
                    {"train_episodes": size, "seed": ts, "episodes": size, "dyn_width": 0, "model": a.model,
                     "features": a.features, "k": a.k if a.model == "knn" else None,
                     "alpha": a.alpha if a.model == "ridge" else None, "data": str(a.data), "pool": a.pool},
                    indent=1) + "\n")
                ck = fit_point(folder, episodes, size, ts, a.model, a.features, a.k, a.alpha)
                score_point(folder, ck, a.pool, a.seeds, a.first_seed, a.horizon, a.workers, a.bootstrap)
                print(f"{folder.name}: scored in {time.time() - t0:.0f} s")
    res = collect(a.out, a.bootstrap)
    for r in res["by_size"]:
        print(f"{r['train_episodes']:6d} episodes, {r['train_seeds']} seed(s): Spearman {r['spearman']}, "
              f"kappa {r['kappa']}")
    if res["pending"]:
        print("not scored yet:", ", ".join(res["pending"]))
    (a.out / "sample_efficiency.json").write_text(json.dumps(res, indent=1, allow_nan=True) + "\n")
    if res["points"]:
        try:
            plot(res, a.out / "sample_efficiency.png")
        except ImportError:   # matplotlib is optional: the JSON holds every number
            print("matplotlib is not installed; wrote sample_efficiency.json without the plot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
