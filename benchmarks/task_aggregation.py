# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rank aggregation across tasks (issue #440): one score per method from many tasks, with uncertainty.

``benchmarks/task_aggregation.json`` lists the methods scored on several tasks and, for each task, the leaderboard
row (``benchmarks/leaderboard_tables.json``) that holds the method there. Per task, a method's score is the
Spearman correlation between physics and imagined final coverage over the task's policies, each result file
against its own physics (as the leaderboard does), averaged over the row's files (dynamics seeds). Two aggregates:

* **normalised mean**: the mean over tasks of the score divided by the reference method's score on that task (the
  physics oracle: the ceiling a pose-predicting model can reach on that task's pool). 1 means "as good as the
  ceiling on every task";
* **mean rank**: the mean over tasks of the method's rank among the methods (1 = best, ties share the average
  rank). It needs no common scale.

Uncertainty: 95% intervals from resampling each task's **policies** with replacement (the same draw for every method
on a task, independent draws across tasks). The tasks' committed results do not all keep per-start-state values, so
start states cannot be resampled for all of them; resampling policies asks how much the aggregate depends on which
policies were in each pool.

Outputs, written by this script only: ``research/results/analysis/task_aggregation.json`` and the generated
leaderboard-style table in ``docs/benchmark/task-aggregation.md``; ``--check`` fails if either is out of date.

    python benchmarks/task_aggregation.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import _average_ranks, spearman  # noqa: E402

CONFIG = ROOT / "benchmarks" / "task_aggregation.json"
TABLES = ROOT / "benchmarks" / "leaderboard_tables.json"
OUT = ROOT / "research" / "results" / "analysis" / "task_aggregation.json"
DOC = ROOT / "docs" / "benchmark" / "task-aggregation.md"
BLOCK = re.compile(r"(<!-- task-aggregation -->\n)(.*?)(<!-- /task-aggregation -->)", re.S)


def _load_scores():
    spec = importlib.util.spec_from_file_location("make_leaderboard", ROOT / "scripts" / "make_leaderboard.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.load_scores


def row_files(files: list, load_scores) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Policies and, per result file of one leaderboard row, its (physics means, imagined means)."""
    names, out = None, []
    for f in files:
        rows = load_scores(f)
        n = [r["policy"] for r in rows]
        if names is not None and sorted(n) != sorted(names):
            raise ValueError(f"{f}: the row's files hold different policies")
        if names is None:
            names = n
        order = [n.index(p) for p in names]
        out.append((np.array([rows[i]["gt"] for i in order], float), np.array([rows[i]["wm"] for i in order], float)))
    assert names is not None
    return names, out


def task_data(cfg: dict, tables: dict, load_scores) -> dict:
    """Per task: the policies and, per method, its result files as (physics means, imagined means)."""
    out = {}
    for task, table in cfg["tasks"].items():
        rows = {r["label"]: r for r in tables[table]["rows"]}
        names, F = None, {}
        for method, labels in cfg["methods"].items():
            if task not in labels:
                raise ValueError(f"{method}: no row for task {task}")
            if labels[task] not in rows:
                raise ValueError(f"{task}: no row {labels[task]!r} in table {table}")
            n, files = row_files(rows[labels[task]]["files"], load_scores)
            if names is None:
                names = n
            elif sorted(n) != sorted(names):
                raise ValueError(f"{task}: {method} was scored on other policies")
            order = [n.index(p) for p in names]
            F[method] = [(g[order], w[order]) for g, w in files]
        assert names is not None
        out[task] = {"policies": names, "files": F, "n": len(names)}
    return out


def aggregate(data: dict, methods: list[str], reference: str, idx: dict | None = None) -> dict:
    """Per-task scores, normalised scores and ranks, and both aggregates; ``idx``: policy indices per task."""
    per_task = {}
    for task, d in data.items():
        i = np.arange(d["n"]) if idx is None else idx[task]
        # each result file against its own physics (as the leaderboard does), averaged over the row's files
        s = np.array([np.mean([spearman(g[i], w[i]) for g, w in d["files"][m]]) for m in methods])
        ref = s[methods.index(reference)]
        rank = _average_ranks(-np.where(np.isnan(s), -np.inf, s)) + 1
        per_task[task] = {"score": s, "normalised": s / ref if ref and np.isfinite(ref) else s * np.nan,
                          "rank": rank}
    norm = np.nanmean([v["normalised"] for v in per_task.values()], 0)
    mean_rank = np.mean([v["rank"] for v in per_task.values()], 0)
    return {"per_task": per_task, "normalised_mean": norm, "mean_rank": mean_rank}


def run(resamples: int = 2000, seed: int = 0, config: Path = CONFIG, tables: Path = TABLES, load_scores=None) -> dict:
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    tab = json.loads(Path(tables).read_text(encoding="utf-8"))["tables"]
    methods, ref = list(cfg["methods"]), cfg["reference"]
    if ref not in methods:
        raise ValueError(f"reference {ref!r} is not one of the methods")
    data = task_data(cfg, tab, load_scores or _load_scores())
    point = aggregate(data, methods, ref)
    rng = np.random.default_rng(seed)
    Ns: list[np.ndarray] = []
    Rs: list[np.ndarray] = []
    for _ in range(resamples):
        idx = {t: rng.integers(0, d["n"], d["n"]) for t, d in data.items()}
        a = aggregate(data, methods, ref, idx)
        Ns.append(a["normalised_mean"])
        Rs.append(a["mean_rank"])
    N, R = np.array(Ns), np.array(Rs)

    def q(x, j):
        v = x[:, j][np.isfinite(x[:, j])]
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else None

    rows = []
    for j, m in enumerate(methods):
        rows.append({"method": m,
                     "per_task": {t: {"spearman": round(float(v["score"][j]), 4), "rank": float(v["rank"][j]),
                                      "normalised": None if not np.isfinite(v["normalised"][j])
                                      else round(float(v["normalised"][j]), 4)}
                                  for t, v in point["per_task"].items()},
                     "normalised_mean": round(float(point["normalised_mean"][j]), 4), "normalised_mean_ci95": q(N, j),
                     "mean_rank": round(float(point["mean_rank"][j]), 4), "mean_rank_ci95": q(R, j)})
    rows.sort(key=lambda r: (r["mean_rank"], -r["normalised_mean"]))
    return {"note": "Generated by benchmarks/task_aggregation.py from committed results; do not edit.",
            "reference": ref, "tasks": cfg["tasks"],
            "policies_per_task": {t: d["n"] for t, d in data.items()},
            "resamples": resamples, "seed": seed, "resample": "policies within each task", "rows": rows}


def table(res: dict) -> str:
    tasks = list(res["tasks"])
    lines = ["| Method | " + " | ".join(f"{t} Spearman" for t in tasks) + " | Normalised mean | Mean rank |",
             "| --- |" + " --- |" * (len(tasks) + 2)]
    for r in res["rows"]:
        nm, nc = r["normalised_mean"], r["normalised_mean_ci95"]
        mr, mc = r["mean_rank"], r["mean_rank_ci95"]
        lines.append(f"| {r['method']} | " + " | ".join(f"{r['per_task'][t]['spearman']:.2f}" for t in tasks)
                     + f" | {nm:.2f} [{nc[0]:.2f}, {nc[1]:.2f}] | {mr:.2f} [{mc[0]:.2f}, {mc[1]:.2f}] |")
    lines += ["", f"Normalised: Spearman divided by the {res['reference'].lower()}'s on the same task. Mean rank: 1 is "
              f"best. 95% intervals from {res['resamples']} resamples of the policies within each task."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="exit 1 if the JSON or the table is out of date")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--markdown", action="store_true", help="only print the leaderboard-style table; write nothing")
    a = p.parse_args(argv)
    res = run(a.resamples, config=a.config)
    if a.markdown:
        print(table(res))
        return 0
    new_json = json.dumps(res, indent=1, allow_nan=False) + "\n"
    doc = a.doc.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{a.doc} has no <!-- task-aggregation --> block")
        return 1
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        for f in stale:
            print(f"out of date: {f}; run python benchmarks/task_aggregation.py")
        return 1 if stale else 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    print(table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
