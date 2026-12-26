"""Calibrated pass probability: map a world model's imagined coverage to P(physics pass).

A world model's imagined final coverage is not a probability that the episode passes in physics (final
coverage >= 0.95). This script fits a monotone map from imagined coverage to physics pass on a dev result
file, with isotonic regression (pool-adjacent-violators, no extra dependency), and applies it unchanged to a
result file of the same model and policies on held-out start states. It reports the Brier score, the expected
calibration error (ECE, equal-width bins) and a reliability table, for the raw rule (probability 1 when the
imagined coverage is at least 0.95, else 0) and for the calibrated probability. Fitting never uses the
held-out file.

    python benchmarks/coverage_calibration.py --dev DEV.json --test TEST.json --out calibration.json [--plot fig.png]

Output JSON::

    {"dev_file": path, "test_file": path, "threshold": 0.95, "bins": int,
     "map": {"x": [...], "p": [...]},              # step function: P(pass) for imagined coverage >= x[i]
     "dev": {...}, "test": {"n": int, "pass_rate": float,
             "raw": {"brier": float, "ece": float}, "calibrated": {"brier": float, "ece": float, "auroc": float},
             "reliability": [{"lo": float, "hi": float, "n": int, "mean_p": float|None, "pass_rate": float|None}]}}

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import SUCCESS_COVERAGE, auroc


def pav(x, y, w=None) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic (non-decreasing) least-squares fit of ``y`` on ``x``.

    Returns the distinct sorted x values and the fitted value at each, a step function that
    ``apply_map`` evaluates. Ties in ``x`` are pooled first.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    xs, inv = np.unique(x, return_inverse=True)
    ws = np.bincount(inv, weights=w)
    ys = np.bincount(inv, weights=w * y) / ws
    # blocks of (value, weight, count of distinct x)
    vals, wts, cnt = [], [], []
    for v, ww in zip(ys, ws):
        vals.append(v)
        wts.append(ww)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            cnt[-1] += c2
    fit = np.repeat(vals, cnt)
    return xs, fit


def apply_map(xs: np.ndarray, p: np.ndarray, x) -> np.ndarray:
    """Evaluate the step function: the fit at the largest knot <= x (the first knot's value below it)."""
    idx = np.searchsorted(xs, np.asarray(x, float), side="right") - 1
    return np.asarray(p)[np.clip(idx, 0, len(xs) - 1)]


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def reliability(p, y, bins: int = 10) -> list[dict]:
    """Equal-width bins of predicted probability: count, mean prediction and observed pass rate."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        out.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                    "mean_p": float(p[m].mean()) if m.any() else None,
                    "pass_rate": float(y[m].mean()) if m.any() else None})
    return out


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted mean |mean prediction - pass rate|."""
    rel = reliability(p, y, bins)
    n = sum(r["n"] for r in rel)
    return float(sum(r["n"] * abs(r["mean_p"] - r["pass_rate"]) for r in rel if r["n"]) / n)


def load(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Policy names and (policies x start states) physics and imagined final coverage."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["policies"]
    return ([r["policy"] for r in rows], np.array([r["gt_final_coverage_per_seed"] for r in rows], float),
            np.array([r["wm_final_coverage_per_seed"] for r in rows], float))


def evaluate(xs, ps, gt, wm, threshold: float, bins: int) -> dict:
    y = (np.ravel(gt) >= threshold).astype(float)
    raw = (np.ravel(wm) >= threshold).astype(float)
    cal = apply_map(xs, ps, np.ravel(wm))
    return {"n": int(y.size), "pass_rate": float(y.mean()),
            "raw": {"brier": brier(raw, y), "ece": ece(raw, y, bins)},
            "calibrated": {"brier": brier(cal, y), "ece": ece(cal, y, bins), "auroc": auroc(cal, y > 0.5)},
            "reliability": reliability(cal, y, bins)}


def calibrate(dev: str, test: str, threshold: float = SUCCESS_COVERAGE, bins: int = 10) -> dict:
    """Fit on ``dev``, evaluate on both; the output JSON of the module docstring."""
    names_d, Gd, Wd = load(dev)
    names_t, Gt, Wt = load(test)
    if names_d != names_t:
        raise ValueError("the dev and test files must hold the same policies in the same order")
    xs, ps = pav(Wd.ravel(), (Gd.ravel() >= threshold).astype(float))
    return {"dev_file": str(dev), "test_file": str(test), "threshold": threshold, "bins": bins,
            "map": {"x": xs.tolist(), "p": ps.tolist()},
            "dev": evaluate(xs, ps, Gd, Wd, threshold, bins), "test": evaluate(xs, ps, Gt, Wt, threshold, bins)}


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
    for split, mark in (("dev", "o"), ("test", "s")):
        r = [b for b in res[split]["reliability"] if b["n"]]
        ax.plot([b["mean_p"] for b in r], [b["pass_rate"] for b in r], marker=mark, label=split)
    ax.set_xlabel("calibrated P(pass)")
    ax.set_ylabel("physics pass rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dev", required=True, help="Result file on dev start states (used for fitting).")
    p.add_argument("--test", required=True, help="Result file of the same model and policies on held-out start states.")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None, help="Write a reliability diagram (needs matplotlib).")
    a = p.parse_args(argv)
    res = calibrate(a.dev, a.test, bins=a.bins)
    for split in ("dev", "test"):
        r = res[split]
        print(f"{split:5s} n={r['n']} pass rate {r['pass_rate']:.3f}  raw: Brier {r['raw']['brier']:.4f} "
              f"ECE {r['raw']['ece']:.4f}  calibrated: Brier {r['calibrated']['brier']:.4f} "
              f"ECE {r['calibrated']['ece']:.4f} AUROC {r['calibrated']['auroc']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    if a.plot:
        plot(res, a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
