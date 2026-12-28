# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Push-T physics parameters from the real Push-T videos, with intervals (issue #420). [EXPERIMENTAL]

The real-to-sim fit (``scripts/real2sim/dynamics/fit_physics.py``) gives one value per parameter. This repeats the
same fit on bootstrap resamples of the real episodes (episodes drawn with replacement, all their segments kept) and
reports each parameter's point estimate with a percentile interval:

    MODO_REAL_DIR=runs/real_pusht_lerobot python benchmarks/physics_intervals.py fit --boot 50 --out physics_intervals.json
    python benchmarks/physics_intervals.py report physics_intervals.json             # Markdown table
    python benchmarks/physics_intervals.py plot physics_intervals.json --out physics_intervals.png

``fit`` needs the prepared real data of ``scripts/real2sim/dynamics`` (``MODO_REAL_DIR``: the tracked T, pusher path
and ``segs_H10.npy``) and refits with the same objective, start and optimiser settings: the segments' final T
position and yaw error after ``H`` steps relative to a T that stands still, Nelder-Mead in log parameters from Modo's
defaults. Each replicate is kept in ``<out>.partial.json``; running the command again continues an interrupted run.

The fit identifies the ratio of turning to sliding resistance better than the absolute values (a position-controlled
pusher pushes as hard as needed), so the report also gives the two ratios ``fl_yaw / fl_xy`` and
``damp_yaw / damp_xy``. Mass enters only through these resistances and is not a separate parameter of the fit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.resume import write_json  # noqa: E402

NAMES = ("fl_xy", "damp_xy", "fl_yaw", "damp_yaw", "mu")
RATIOS = {"fl_yaw/fl_xy": ("fl_yaw", "fl_xy"), "damp_yaw/damp_xy": ("damp_yaw", "damp_xy")}

FitFn = Callable[[np.ndarray], dict[str, float]]


def resample(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of a bootstrap sample: groups (episodes) drawn with replacement, every item of a drawn group kept."""
    groups = np.asarray(groups)
    ids = np.unique(groups)
    pick = rng.choice(ids, len(ids), replace=True)
    by = {g: np.flatnonzero(groups == g) for g in ids}
    return np.concatenate([by[g] for g in pick])


def with_ratios(params: dict[str, float]) -> dict[str, float]:
    out = dict(params)
    for name, (a, b) in RATIOS.items():
        if a in params and b in params and params[b] != 0:
            out[name] = float(params[a] / params[b])
    return out


def bootstrap(groups: np.ndarray, fit: FitFn, n_boot: int, seed: int = 0, partial: Path | None = None,
              identity: dict[str, Any] | None = None, log=print) -> dict[str, Any]:
    """The point fit on all items and ``n_boot`` refits on episode resamples; replicate ``b`` uses the ``b``-th draw
    of a generator seeded with ``seed``, so a resumed run gives the same samples as an uninterrupted one."""
    ident = {"n_boot": int(n_boot), "seed": int(seed), "items": int(len(groups)), **(identity or {})}
    state: dict[str, Any] = {"identity": ident, "point": None, "replicates": []}
    if partial is not None and partial.exists():
        old = json.loads(partial.read_text())
        if old.get("identity") == ident:
            state = old
    if state["point"] is None:
        state["point"] = with_ratios(fit(np.arange(len(groups))))
        if partial is not None:
            write_json(partial, state)
    rng = np.random.default_rng(seed)
    draws = [resample(groups, rng) for _ in range(int(n_boot))]
    for b in range(len(state["replicates"]), int(n_boot)):
        state["replicates"].append(with_ratios(fit(draws[b])))
        if partial is not None:
            write_json(partial, state)
        log(f"replicate {b + 1}/{n_boot}")
    return state


def intervals(point: dict[str, float], replicates: Sequence[dict[str, float]], level: float = 0.95
              ) -> dict[str, dict[str, float]]:
    """Per parameter: the point estimate, the bootstrap median and the percentile interval at ``level``."""
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for name, value in point.items():
        v = np.array([r[name] for r in replicates if name in r], float)
        if not len(v):
            continue
        lo, hi = np.percentile(v, [lo_q, hi_q])
        out[name] = {"point": float(value), "median": float(np.median(v)), "low": float(lo), "high": float(hi),
                     "relative_width": float((hi - lo) / abs(value)) if value else float("nan")}
    return out


def table(result: dict[str, Any]) -> str:
    lvl = int(round(100 * result["level"]))
    lines = [f"| parameter | point | bootstrap median | {lvl}% interval | width / point |", "|---|---:|---:|---|---:|"]
    for name, r in result["intervals"].items():
        lines.append(f"| {name} | {r['point']:.4g} | {r['median']:.4g} | {r['low']:.4g} to {r['high']:.4g} | "
                     f"{r['relative_width']:.2f} |")
    return "\n".join(lines)


def plot(result: dict[str, Any], out: Path) -> None:
    """Each interval relative to its point estimate, on a log axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result["intervals"])
    r = result["intervals"]
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(names) + 1.2))
    for i, n in enumerate(names):
        p = r[n]["point"]
        ax.plot([r[n]["low"] / p, r[n]["high"] / p], [i, i], color="#3b6ea5", lw=3)
        ax.plot([1.0], [i], "o", color="#222222")
    ax.set_yticks(range(len(names)), names)
    ax.set_xscale("log")
    ax.axvline(1.0, color="#999999", lw=0.8)
    ax.set_xlabel(f"{int(round(100 * result['level']))}% bootstrap interval / point estimate")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def real_fit(horizon: int = 10, max_segments: int = 500, maxfev: int = 160, seed: int = 0
             ) -> tuple[np.ndarray, FitFn, dict[str, Any]]:
    """Episode ids of the training segments and the fit of ``fit_physics.py`` on a subset of them."""
    dyn = ROOT / "scripts" / "real2sim" / "dynamics"
    sys.path.insert(0, str(dyn))
    from scipy.optimize import minimize

    import evaluate  # type: ignore[import-not-found]  # loads the prepared real data
    import replay  # type: ignore[import-not-found]
    import segments  # type: ignore[import-not-found]

    data = os.environ.get("MODO_REAL_DIR", "runs/real_pusht_lerobot")
    sg = np.load(f"{data}/segs_H{horizon}.npy")
    tr = sg[sg["moving"] & ~sg["test"]]
    tr = tr[np.random.default_rng(seed).choice(len(tr), min(max_segments, len(tr)), replace=False)]
    groups = np.asarray(segments.ep)[tr["k"]]
    x0 = np.log([replay.DEFAULT[n] for n in NAMES])
    radius = segments.ROD_R / replay.SCALE

    def fit(idx: np.ndarray) -> dict[str, float]:
        sub = tr[idx]
        base = evaluate.still(sub, horizon).mean(0)

        def params(x):
            p = dict(zip(NAMES, np.exp(x)))
            p["mu_p"] = p["mu"]
            p["radius"] = radius
            return p

        def objective(x):
            e = evaluate.run(params(x), sub, horizon).mean(0)
            return float(e[0] / base[0] + e[1] / base[1])

        simplex = np.vstack([x0, np.eye(len(NAMES)) * 0.7 + x0])
        r = minimize(objective, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, maxfev=maxfev, xatol=1e-3, fatol=1e-4))
        return {n: float(v) for n, v in zip(NAMES, np.exp(r.x))}

    ident = {"horizon": horizon, "max_segments": max_segments, "maxfev": maxfev, "segments_seed": seed,
             "segments": int(len(tr)), "episodes": int(len(np.unique(groups)))}
    return groups, fit, ident


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="point fit and bootstrap refits on the prepared real data")
    f.add_argument("--boot", type=int, default=50)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--level", type=float, default=0.95)
    f.add_argument("--horizon", type=int, default=10)
    f.add_argument("--max-segments", type=int, default=500)
    f.add_argument("--maxfev", type=int, default=160)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="Markdown table of a result")
    r.add_argument("result", type=Path)
    p = sub.add_parser("plot", help="intervals relative to the point estimates")
    p.add_argument("result", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        groups, fit, ident = real_fit(a.horizon, a.max_segments, a.maxfev)
        state = bootstrap(groups, fit, a.boot, a.seed, partial=a.out.with_name(a.out.name + ".partial.json"),
                          identity=ident)
        result = {"kind": "physics_intervals", "method": "episode bootstrap of the real-to-sim fit", "level": a.level,
                  **state["identity"], "intervals": intervals(state["point"], state["replicates"], a.level),
                  "point": state["point"], "replicates": state["replicates"]}
        write_json(a.out, result, indent=2, newline=True)
        print(table(result))
    elif a.cmd == "report":
        print(table(json.loads(a.result.read_text())))
    else:
        plot(json.loads(a.result.read_text()), a.out)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
