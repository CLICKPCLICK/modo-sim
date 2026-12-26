"""Rank intervals for leaderboard rows: which world models can the benchmark tell apart?

The leaderboard lists point estimates, so two rows whose difference is within start-state noise still look
ordered. For one table of ``benchmarks/leaderboard_tables.json``, this script resamples the start states
with replacement, jointly for every row scored on the same pool (same policies and start states). In each
resample it recomputes each row's metric from the policies' mean coverage and ranks the rows. A row with
several result files (dynamics seeds) averages their imagined coverage per episode. Each row's 95% rank
interval is the 2.5% to 97.5% quantile of its rank over the resamples. Rows whose intervals do not overlap
are distinguishable. Nothing in the leaderboard files changes.

    python benchmarks/leaderboard_rank_intervals.py --table mixed-family --metric spearman --out ranks.json

Rows without per-start-state lists (older result layouts) and rows on a different pool from the table's
largest group are listed with a reason and left out of the ranking.

Output JSON::

    {"table": name, "metric": "spearman"|"mmrv", "resamples": int, "seed": int, "n_start_states": int,
     "rows": [{"label": str, "files": [...], "point": float, "rank_point": float,
               "rank_lo": float, "rank_hi": float, "rank_mean": float}, ...],
     "distinguishable": [[label_a, label_b], ...],      # a's whole interval is better than b's
     "excluded": [{"label": str, "reason": str}, ...]}

Ranks are 1 = best. Ties share the average rank. Spearman is ranked high-first and MMRV low-first.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from modo_sim.bench.metrics import _average_ranks, mmrv, spearman

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "benchmarks" / "leaderboard_tables.json"
METRICS = {"spearman": (spearman, True), "mmrv": (mmrv, False)}   # (function, higher is better)


def _load_scores():
    spec = importlib.util.spec_from_file_location("make_leaderboard", ROOT / "scripts" / "make_leaderboard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_scores


def row_arrays(files: list, load_scores=None) -> tuple[list[str], np.ndarray, np.ndarray] | str:
    """(policies, G, W) with G, W (policies x start states), W averaged over the row's files; or a reason."""
    load_scores = load_scores or _load_scores()
    Gs, Ws, names = [], [], None
    for f in files:
        rows = load_scores(f)
        if any(r.get("gt_seeds") is None or r.get("wm_seeds") is None for r in rows):
            return "no per-start-state data in " + (f if isinstance(f, str) else f["file"])
        n = [r["policy"] for r in rows]
        if names is not None and n != names:
            return "the row's files hold different policies"
        names = n
        Gs.append(np.array([r["gt_seeds"] for r in rows], float))
        Ws.append(np.array([r["wm_seeds"] for r in rows], float))
    if any(g.shape != Gs[0].shape for g in Gs):
        return "the row's files have different start states"
    return names, Gs[0], np.mean(Ws, axis=0)


def rank_intervals(rows: list[tuple[str, np.ndarray, np.ndarray]], metric: str = "spearman",
                   resamples: int = 2000, seed: int = 0) -> list[dict]:
    """``rows``: (label, G, W) on one shared pool. Returns point metric, point rank and the 95% rank interval."""
    fn, higher = METRICS[metric]
    n = rows[0][1].shape[1]

    def ranks(vals: np.ndarray) -> np.ndarray:
        v = np.where(np.isnan(vals), -np.inf if higher else np.inf, vals)
        return _average_ranks(-v if higher else v) + 1

    point = np.array([fn(G.mean(1), W.mean(1)) for _, G, W in rows])
    rng = np.random.default_rng(seed)
    R = np.empty((resamples, len(rows)))
    for b in range(resamples):
        idx = rng.integers(0, n, n)
        R[b] = ranks(np.array([fn(G[:, idx].mean(1), W[:, idx].mean(1)) for _, G, W in rows]))
    lo, hi = np.quantile(R, [0.025, 0.975], axis=0)
    rp = ranks(point)
    return [{"label": lab, "point": float(p), "rank_point": float(r), "rank_lo": float(a), "rank_hi": float(c),
             "rank_mean": float(m)} for (lab, _, _), p, r, a, c, m in zip(rows, point, rp, lo, hi, R.mean(0))]


def distinguishable(rows: list[dict]) -> list[list[str]]:
    """Pairs (a, b) where a's worst rank is still better than b's best rank."""
    return [[a["label"], b["label"]] for a in rows for b in rows if a["rank_hi"] < b["rank_lo"]]


def analyse(table: str, metric: str = "spearman", resamples: int = 2000, seed: int = 0,
            tables_path: Path = TABLES, load_scores=None) -> dict:
    """The output JSON of the module docstring."""
    cfg = json.loads(Path(tables_path).read_text(encoding="utf-8"))["tables"][table]
    usable, excluded = [], []
    for r in cfg["rows"]:
        got = row_arrays(r["files"], load_scores)
        if isinstance(got, str):
            excluded.append({"label": r["label"], "reason": got})
        else:
            usable.append((r["label"], r["files"], *got))
    groups: dict = {}
    for u in usable:
        groups.setdefault((tuple(u[2]), u[3].shape[1]), []).append(u)
    out = {"table": table, "metric": metric, "resamples": int(resamples), "seed": int(seed), "n_start_states": None,
           "rows": [], "distinguishable": [], "excluded": excluded}
    if not groups:
        return out
    key = max(groups, key=lambda k: (len(groups[k]), k[1]))
    for k, g in groups.items():
        if k != key:
            excluded += [{"label": u[0], "reason": "scored on a different pool from the table's largest group"}
                         for u in g]
    main_rows = groups[key]
    files = {u[0]: u[1] for u in main_rows}
    res = rank_intervals([(u[0], u[3], u[4]) for u in main_rows], metric, resamples, seed)
    for r in res:
        r["files"] = files[r["label"]]
    out |= {"n_start_states": int(key[1]), "rows": res, "distinguishable": distinguishable(res)}
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--table", required=True, help="Table name in benchmarks/leaderboard_tables.json.")
    p.add_argument("--metric", choices=sorted(METRICS), default="spearman")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = analyse(a.table, a.metric, a.resamples, a.seed)
    print(f"table {a.table}, {a.metric}, {res['n_start_states']} start states, {a.resamples} resamples")
    for r in sorted(res["rows"], key=lambda r: r["rank_point"]):
        print(f"  rank {r['rank_point']:4.1f}  [{r['rank_lo']:4.1f}, {r['rank_hi']:4.1f}]  {a.metric} {r['point']:6.3f}  "
              f"{r['label'][:70]}")
    for e in res["excluded"]:
        print(f"  left out: {e['label'][:60]} ({e['reason']})")
    print(f"distinguishable pairs: {len(res['distinguishable'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
