# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Ranking under policy-pool changes (issue #476): does leaving 1 to 3 policies out change which world model wins?

A benchmark conclusion should not hinge on which policies happened to be in the pool. This reads every committed
Fidelity result under ``research/results/`` and groups the files into **tracks**: the same environment, policy
pool, start states (first seed and count), horizon and protocol. Inside a track each file is one evaluated world
model (its file name is the label). For every way of leaving ``k`` policies out (``k`` = 1, 2, 3, while at least
``--min-policies`` stay), each model is scored again on the remaining policies from the per-policy mean coverages
in its file: Spearman with physics (higher is better) and MMRV (lower is better). Reported per track and ``k``:

* **order unchanged**: the share of left-out sets after which the models come in the same order as on the full
  pool (ties count as their own order);
* **top kept**: the share after which the full pool's best model is still best (tied best counts);
* **Kendall tau-b** between the models' scores on the full pool and on the reduced pool, averaged over the sets;
* for every two models next to each other in the full pool's order, the share of sets in which they swap places;

A model whose score is undefined (NaN: it predicts one coverage for every policy) ranks last.
* for every model, the lowest and highest score over the sets.

Files without a recorded first seed cannot be matched to a track (their start states are unknown) and are listed
under ``skipped``. Outputs are written by this script only: ``research/results/analysis/pool_stability.json`` and
the generated block of ``docs/benchmark/pool-stability.md``. ``--check`` fails if either is out of date.

    python benchmarks/pool_stability.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import kendall_tau_b, mmrv, spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "pool_stability.json"
DOC = ROOT / "docs" / "benchmark" / "pool-stability.md"
BLOCK = re.compile(r"(<!-- pool-stability -->\n)(.*?)(<!-- /pool-stability -->)", re.S)
METRICS = {"spearman": True, "mmrv": False}      # higher is better?
KS = (1, 2, 3)


def load_results(root: Path) -> tuple[dict, list[dict]]:
    """Tracks (key -> list of models) and the skipped files, from every Fidelity result under ``root``."""
    tracks: dict[tuple, list[dict]] = defaultdict(list)
    skipped = []
    for f in sorted(root.rglob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("summary"), dict) or not isinstance(d.get("policies"), list):
            continue
        pol = d["policies"]
        if len(pol) < 2 or not all(isinstance(r, dict) and "gt_final_coverage" in r and "wm_final_coverage" in r
                                   for r in pol):
            continue
        s, rel = d["summary"], f.relative_to(root).as_posix()
        if s.get("first_seed") is None:
            skipped.append({"file": rel, "why": "no first seed recorded: start states unknown"})
            continue
        n = len(pol[0].get("gt_final_coverage_per_seed") or []) or s.get("seeds")
        key = (s.get("env_id") or "ModoPushT-v0", tuple(sorted(r["policy"] for r in pol)), int(s["first_seed"]),
               n, s.get("horizon"), str(s.get("protocol")))
        tracks[key].append({"label": f.stem, "file": rel,
                            "gt": {r["policy"]: float(r["gt_final_coverage"]) for r in pol},
                            "wm": {r["policy"]: float(r["wm_final_coverage"]) for r in pol}})
    return dict(tracks), skipped


def score(model: dict, names: list[str], metric: str) -> float:
    g = [model["gt"][n] for n in names]
    w = [model["wm"][n] for n in names]
    return float(spearman(g, w) if metric == "spearman" else mmrv(g, w))


def ranks(scores: np.ndarray, higher: bool) -> tuple:
    """Order of models as a tuple of dense ranks (ties share a rank); an undefined score (NaN: the model predicts
    one coverage for every policy) ranks last."""
    v = np.where(np.isnan(scores), -np.inf, scores if higher else -scores)
    uniq = sorted(set(np.round(v, 12)), reverse=True)
    return tuple(uniq.index(x) for x in np.round(v, 12))


def stability(models: list[dict], names: list[str], metric: str, k: int) -> dict:
    """Stability of one track's model comparison under every way of leaving ``k`` policies out."""
    higher = METRICS[metric]
    full = np.array([score(m, names, metric) for m in models])
    full_order = ranks(full, higher)
    best = set(np.flatnonzero(np.array(full_order) == 0))
    sets = list(itertools.combinations(names, k))
    same = top = 0
    taus: list[float] = []
    per_model: list[list[float]] = [[] for _ in models]
    flips = np.zeros((len(models), len(models)))
    for drop in sets:
        keep = [n for n in names if n not in drop]
        sc = np.array([score(m, keep, metric) for m in models])
        for i, v in enumerate(sc):
            per_model[i].append(v)
        order = ranks(sc, higher)
        same += order == full_order
        top += bool(best & set(np.flatnonzero(np.array(order) == 0)))
        ok = np.isfinite(full) & np.isfinite(sc)
        if ok.sum() >= 2 and np.ptp(full[ok]) > 0 and np.ptp(sc[ok]) > 0:
            taus.append(kendall_tau_b(full[ok], sc[ok]))
        o_full, o_new = np.array(full_order, float), np.array(order, float)
        d_full = np.sign(o_full[None] - o_full[:, None])
        d_new = np.sign(o_new[None] - o_new[:, None])
        flips += (d_full * d_new) < 0
    out: dict = {"left_out": k, "sets": len(sets),
           "order_unchanged": same / len(sets), "top_kept": top / len(sets),
           "kendall_tau_b_mean": float(np.mean(taus)) if taus else None,
           "models": {m["label"]: {"full": None if not np.isfinite(full[i]) else float(full[i]),
                                   "min": float(np.nanmin(per_model[i])) if np.any(np.isfinite(per_model[i])) else None,
                                   "max": float(np.nanmax(per_model[i])) if np.any(np.isfinite(per_model[i])) else None}
                      for i, m in enumerate(models)}}
    if len(models) >= 2:      # neighbours in the full pool's order: the swaps that change a conclusion
        by_rank = sorted(range(len(models)), key=lambda i: (full_order[i], models[i]["label"]))
        out["neighbour_flips"] = {f"{models[i]['label']} vs {models[j]['label']}": float(flips[i, j] / len(sets))
                                  for i, j in zip(by_rank, by_rank[1:])}
    return _round(out)


def _round(x, digits: int = 4):
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    return x


def run(root: Path = RESULTS, min_policies: int = 4) -> dict:
    tracks, skipped = load_results(root)
    out_tracks = []
    for key, models in sorted(tracks.items(), key=lambda kv: (kv[0][0], kv[0][2], -len(kv[1]))):
        names = list(key[1])
        entry = {"env_id": key[0], "policies": names, "first_seed": key[2], "start_states": key[3],
                 "horizon": key[4], "protocol": key[5], "models": [m["file"] for m in models], "metrics": {}}
        for metric in METRICS:
            entry["metrics"][metric] = [stability(models, names, metric, k) for k in KS
                                        if len(names) - k >= min_policies]
        out_tracks.append(entry)
    return {"note": "Generated by benchmarks/pool_stability.py from the committed Fidelity results; do not edit.",
            "left_out": list(KS), "min_policies": min_policies, "tracks": out_tracks, "skipped": skipped}


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def table(res: dict) -> str:
    """Summary per track: Spearman ordering stability for tracks with at least two models."""
    lines = ["| Track | Models | Left out | Order unchanged | Best model kept | Mean Kendall tau-b |",
             "| --- | --- | --- | --- | --- | --- |"]
    n = 0
    for t in res["tracks"]:
        if len(t["models"]) < 2:
            continue
        name = f"{t['env_id']}, {len(t['policies'])} policies, {t['start_states']} start states from {t['first_seed']}"
        for s in t["metrics"]["spearman"]:
            tau = "n/a" if s["kendall_tau_b_mean"] is None else f"{s['kendall_tau_b_mean']:.2f}"
            lines.append(f"| {name} | {len(t['models'])} | {s['left_out']} | {_pct(s['order_unchanged'])} | "
                         f"{_pct(s['top_kept'])} | {tau} |")
            n += 1
    if not n:
        lines.append("| no track has two models | | | | | |")
    lines += ["", f"{len(res['skipped'])} result files were skipped because they record no first seed; the JSON lists "
              "them, and MMRV, swaps of neighbouring models and per-model score ranges."]
    return "\n".join(lines) + "\n"


def _dump(res: dict) -> str:
    """JSON with one line per track and per skipped file, so the record stays small as results are added."""
    def one(v: object) -> str:
        return json.dumps(v, allow_nan=False, separators=(",", ":"))
    lines = ["{"]
    keys = list(res)
    for i, k in enumerate(keys):
        end = "," if i < len(keys) - 1 else ""
        v = res[k]
        if isinstance(v, list) and v and isinstance(v[0], dict):
            items = [f"  {one(x)}" + ("," if j < len(v) - 1 else "") for j, x in enumerate(v)]
            lines += [f" {json.dumps(k)}: ["] + items + [f" ]{end}"]
        else:
            lines.append(f" {json.dumps(k)}: {json.dumps(v, allow_nan=False)}{end}")
    return "\n".join(lines + ["}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--min-policies", type=int, default=4, help="never score a pool smaller than this")
    p.add_argument("--check", action="store_true", help="fail if the JSON or the doc block is out of date")
    a = p.parse_args(argv)
    if a.min_policies < 3:
        p.error("--min-policies must be >= 3 (a rank correlation needs three policies)")
    res = run(a.results, a.min_policies)
    new_json = _dump(res)
    doc = a.doc.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{a.doc} has no <!-- pool-stability --> block")
        return 2
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/pool_stability.py)")
            return 1
        print("pool stability: up to date")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    print(f"{len(res['tracks'])} tracks, {len(res['skipped'])} files skipped -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
