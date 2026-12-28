# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start-state power analysis (issue #367): how many start states make the headline intervals 0.1 wide?

For each stored result file with per-start-state scores, this subsamples ``n`` of its start states (without
replacement, ``n`` from 5 up to all of them) and, at each ``n``, takes the width of the 95% bootstrap interval of

* the **core Spearman** (``random`` and ``hold`` left out), from ``modo_sim.bench.fidelity.bootstrap_ci``, and
* the **verdict kappa**, from ``modo_sim.bench.verdicts.verdict_intervals``,

the same functions, resampling and pass threshold the benchmark uses for ``summary.core.ci95`` and
``summary.verdicts.ci95``. The median width over the subsamples gives one curve per metric; the answer is the
smallest ``n`` from which the median width stays below 0.1, or ``>N`` (censored) when the file's own ``N`` start
states are not enough. Where it is censored, ``projected_needed`` extrapolates the curve with ``width = a /
sqrt(n)``; that is a projection, not a measurement. No new rollouts.

    python benchmarks/power_analysis.py --out research/results/analysis/start_state_power.json

Without file arguments it reads the files behind the leaderboard (``benchmarks/leaderboard_tables.json``) that keep
per-start-state scores.

``--real-protocol`` instead prints how many real episodes per policy the Real Push-T Protocol needs for common
targets (issue #497; ``modo_sim.real.power``), the table in ``docs/benchmark/real-protocol.md``::

    python benchmarks/power_analysis.py --real-protocol [--out real_protocol_power.json]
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

from modo_sim.bench.fidelity import bootstrap_ci  # noqa: E402
from modo_sim.bench.metrics import SUCCESS_COVERAGE, TRIVIAL_POLICIES  # noqa: E402
from modo_sim.bench.verdicts import verdict_intervals  # noqa: E402

RESULTS = ROOT / "research" / "results"
TARGET_WIDTH = 0.1
GRID = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)


def _subset(rows: list[dict], idx: np.ndarray) -> list[dict]:
    return [{"policy": r["policy"],
             "gt_final_coverage_per_seed": [r["gt_final_coverage_per_seed"][i] for i in idx],
             "wm_final_coverage_per_seed": [r["wm_final_coverage_per_seed"][i] for i in idx]} for r in rows]


def widths(rows: list[dict], n_boot: int = 200, seed: int = 0) -> dict:
    """Interval widths of core Spearman and kappa for these rows (None where undefined)."""
    ci = bootstrap_ci(rows, n_boot, seed=seed, exclude=TRIVIAL_POLICIES)
    sp = None if ci is None or any(np.isnan(ci["spearman"])) else ci["spearman"][1] - ci["spearman"][0]
    G = [np.asarray(r["gt_final_coverage_per_seed"]) >= SUCCESS_COVERAGE for r in rows]
    W = [np.asarray(r["wm_final_coverage_per_seed"]) >= SUCCESS_COVERAGE for r in rows]
    vi = verdict_intervals(G, W, n_boot, seed=seed)
    k = None if vi is None or vi.get("kappa") is None else vi["kappa"][1] - vi["kappa"][0]
    return {"core_spearman": sp, "kappa": k}


def curve(rows: list[dict], grid=GRID, subsamples: int = 10, n_boot: int = 200, seed: int = 0) -> dict:
    """Median interval width against the number of start states, for both metrics."""
    n_all = len(rows[0]["gt_final_coverage_per_seed"])
    ns = sorted({n for n in grid if n < n_all} | {n_all})
    rng = np.random.default_rng(seed)
    out: dict = {"n": ns, "core_spearman": [], "kappa": []}
    for n in ns:
        reps = 1 if n == n_all else subsamples
        got: dict[str, list[float]] = {"core_spearman": [], "kappa": []}
        for r in range(reps):
            idx = np.arange(n_all) if n == n_all else np.sort(rng.choice(n_all, n, replace=False))
            for k, v in widths(_subset(rows, idx), n_boot, seed + r).items():
                if v is not None:
                    got[k].append(v)
        for k in got:
            out[k].append(float(np.median(got[k])) if got[k] else None)
    return out


def needed(ns: list[int], w: list[float | None], target: float = TARGET_WIDTH) -> dict:
    """Smallest n from which the median width stays below ``target`` for every larger n; ``>N`` when none.

    "Stays below" matters for kappa: with a model that rarely passes an episode, small subsamples often hold no pass
    at all, kappa is then constant or undefined, and a single narrow width at small n means nothing.
    """
    ok = [x is not None and x < target for x in w]
    for i, n in enumerate(ns):
        if all(ok[i:]):
            return {"n": n, "censored": False}
    return {"n": ns[-1], "censored": True}


def projected(ns: list[int], w: list[float | None], target: float = TARGET_WIDTH, n_min: int = 10) -> dict | None:
    """Extrapolation, labelled as such: fit ``width = a / sqrt(n)`` to the curve (n >= ``n_min``) and solve for
    ``target``. None when fewer than two points are usable; ``constant`` when every width is zero (the metric does
    not vary, for example a Spearman of 1 in every resample), which says nothing about precision."""
    pts = [(n, x) for n, x in zip(ns, w) if x is not None and n >= n_min]
    if pts and all(x < 1e-9 for _, x in pts):
        return {"constant": True}
    pts = [(n, x) for n, x in pts if x > 0]
    if len(pts) < 2:
        return None
    n_arr, x_arr = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    a = float(np.sum(x_arr / np.sqrt(n_arr)) / np.sum(1.0 / n_arr))       # least squares for x = a / sqrt(n)
    return {"constant": False, "a": a, "n": int(np.ceil((a / target) ** 2))}


def leaderboard_files() -> list[str]:
    tables = json.loads((ROOT / "benchmarks" / "leaderboard_tables.json").read_text(encoding="utf-8"))["tables"]
    out = []
    for t in tables.values():
        for row in t["rows"]:
            for f in row["files"]:
                if isinstance(f, str) and f not in out and _has_seeds(f):
                    out.append(f)
    return out


def _load(f: str) -> dict:
    p = Path(f)
    return json.loads((p if p.is_absolute() or p.exists() else RESULTS / f).read_text(encoding="utf-8"))


def _has_seeds(f: str) -> bool:
    d = _load(f)
    pol = d.get("policies") if isinstance(d, dict) else None
    return bool(pol) and isinstance(pol[0], dict) and "gt_final_coverage_per_seed" in pol[0]


def analyse(files: list[str], subsamples: int = 20, n_boot: int = 200, seed: int = 0, log=print) -> dict:
    res: dict = {"description": "Median width of the 95% bootstrap interval of core Spearman and verdict kappa "
                                "against the number of start states (subsampled without replacement), and the "
                                "smallest number of start states from which the width stays below 0.1 (censored "
                                "where none is).",
                 "target_width": TARGET_WIDTH, "subsamples": subsamples, "n_boot": n_boot, "seed": seed,
                 "files": {}}
    for f in files:
        d = _load(f)
        rows = d["policies"]
        c = curve(rows, subsamples=subsamples, n_boot=n_boot, seed=seed)
        s = d.get("summary") or {}
        res["files"][f] = {"world_model": s.get("world_model"), "env_id": s.get("env_id"),
                           "n_start_states": c["n"][-1], "n_policies": len(rows), "curve": c,
                           "needed": {k: needed(c["n"], c[k]) for k in ("core_spearman", "kappa")},
                           "projected_needed": {k: _checked(projected(c["n"], c[k]), needed(c["n"], c[k]))
                                                for k in ("core_spearman", "kappa")}}
        e, q = res["files"][f]["needed"], res["files"][f]["projected_needed"]
        log(f"{f}: core Spearman {_fmt(e['core_spearman'])} (projected {_fmtp(q['core_spearman'])}), "
            f"kappa {_fmt(e['kappa'])} (projected {_fmtp(q['kappa'])}) start states")
    return res


def _fmt(e: dict) -> str:
    return f">{e['n']}" if e["censored"] else str(e["n"])


def _checked(q: dict | None, e: dict) -> dict | None:
    """Only a censored answer needs a projection; one at or below the measured N contradicts the measurement (the
    width did not fall as 1/sqrt(n)), so it is flagged instead of reported."""
    if q is None or q["constant"] or not e["censored"]:
        return q
    if q["n"] <= e["n"]:
        return {"constant": False, "a": q["a"], "n": None, "fit_disagrees": True}
    return q


def _fmtp(q: dict | None) -> str:
    if q is None:
        return "n/a"
    if q["constant"]:
        return "constant"
    return "fit disagrees" if q.get("fit_disagrees") else str(q["n"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="*", help="result files (default: the leaderboard's files with per-seed scores)")
    p.add_argument("--subsamples", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--real-protocol", action="store_true",
                   help="print the episodes-per-policy table of the Real Push-T Protocol instead (issue #497)")
    a = p.parse_args(argv)
    if a.real_protocol:
        from modo_sim.real.power import protocol_table, table_markdown

        res = protocol_table(seed=a.seed)
        print(table_markdown(res))
    else:
        res = analyse(a.files or leaderboard_files(), a.subsamples, a.n_boot, a.seed)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
