# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Is held-out prediction error a good proxy for evaluator quality? (issue #457)

Model authors usually pick a world model by its validation loss. This asks whether a world model with a lower
held-out prediction error also ranks policies better. It reads only committed result files:

* **validation error**: the open-loop T-block position error (cm) of each world model on held-out random-interaction
  episodes at horizons 1, 5, 10, 25 and 50 steps, from the training and evaluation logs of Kaggle runs 9, 20 and 24
  (the same evaluation in all three: held-out random episodes, the same horizons);
* **evaluator quality**: Spearman with physics, MMRV and mean absolute gap of the same world model on the
  Fidelity benchmark (dose study, ``matched`` protocol, 30 start states, 10 policies; run 29).

Twelve world models of the dose study have both (expert share 10% to 80%, one to three training seeds). For every
horizon and metric the script reports the Spearman rank correlation across models between validation error and
evaluator quality, signed so that a positive value means "lower validation error goes with a better evaluator",
with a 95% bootstrap interval over models (2,000 resamples, seed 0). It also asks the practical question inside
each expert share with two or more seeds: does the seed with the lowest validation error have the best Spearman?

Outputs are written by this script only: ``research/results/analysis/val_loss_vs_fidelity.json`` and the generated
block of ``docs/benchmark/val-loss.md``. ``--check`` fails if either is out of date.

    python benchmarks/val_loss_vs_fidelity.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "val_loss_vs_fidelity.json"
DOC = ROOT / "docs" / "benchmark" / "val-loss.md"
BLOCK = re.compile(r"(<!-- val-loss -->\n)(.*?)(<!-- /val-loss -->)", re.S)
HORIZONS = (1, 5, 10, 25, 50)
# metric -> True when higher is better
METRICS = {"spearman": True, "mmrv": False, "mean_abs_gap": False}
# (model, expert share, evaluation file, key in its "models", fidelity file); all under research/results/push_t
MODELS = (
    ("mix10_s0", 0.1, "world_model_expert_dose_gpu_training.json", "mix10_s0", "fidelity_dose_wm_mix10_s0.json"),
    ("mix20_s2", 0.2, "world_model_expert_dose_gpu_training.json", "mix20_s2", "fidelity_dose_wm_mix20_s2.json"),
    ("mix30_s1", 0.3, "kaggle_run24_wm_eval.json", "wm_mix30_s1", "fidelity_dose_wm_mix30_s1.json"),
    ("mix30_s2", 0.3, "kaggle_run24_wm_eval.json", "wm_mix30_s2", "fidelity_dose_wm_mix30_s2.json"),
    ("mix40_s0", 0.4, "world_model_expert_dose_gpu_training.json", "mix40_s0", "fidelity_dose_wm_mix40_s0.json"),
    ("mix40_s1", 0.4, "world_model_expert_dose_gpu_training.json", "mix40_s1", "fidelity_dose_wm_mix40_s1.json"),
    ("mix60_s0", 0.6, "kaggle_run20_wm_eval.json", "wm_mix60_s0", "fidelity_dose_wm_mix60_s0.json"),
    ("mix60_s1", 0.6, "kaggle_run20_wm_eval.json", "wm_mix60_s1", "fidelity_dose_wm_mix60_s1.json"),
    ("mix60_s2", 0.6, "kaggle_run24_wm_eval.json", "wm_mix60_s2", "fidelity_dose_wm_mix60_s2.json"),
    ("mix80_s0", 0.8, "kaggle_run20_wm_eval.json", "wm_mix80_s0", "fidelity_dose_wm_mix80_s0.json"),
    ("mix80_s1", 0.8, "kaggle_run20_wm_eval.json", "wm_mix80_s1", "fidelity_dose_wm_mix80_s1.json"),
    ("mix80_s2", 0.8, "kaggle_run24_wm_eval.json", "wm_mix80_s2", "fidelity_dose_wm_mix80_s2.json"),
)


def _round(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def collect(results: Path = RESULTS) -> list[dict]:
    """One row per world model: its validation errors per horizon and its Fidelity summary metrics."""
    rows = []
    for name, share, ev_file, key, fid_file in MODELS:
        ev = json.loads((results / "push_t" / ev_file).read_text())["models"][key]
        err = ev["t_block_pos_err_cm"]
        if len(err) != len(HORIZONS):
            raise ValueError(f"{ev_file}:{key}: expected {len(HORIZONS)} horizons, got {len(err)}")
        s = json.loads((results / "push_t" / fid_file).read_text())["summary"]
        if s.get("protocol") != "matched" or s.get("seeds") != 30 or s.get("n_policies") != 10:
            raise ValueError(f"{fid_file}: not the dose study's setting (matched, 30 seeds, 10 policies)")
        rows.append({"model": name, "expert_share": share, "val_err_cm": dict(zip(map(str, HORIZONS), err)),
                     **{m: s[m] for m in METRICS}, "sources": [f"push_t/{ev_file}", f"push_t/{fid_file}"]})
    return rows


def signed_spearman(val_err: Sequence[float] | np.ndarray, metric: Sequence[float] | np.ndarray,
                    higher_is_better: bool) -> float:
    """Spearman across models, signed so that +1 means 'lower validation error, better evaluator'."""
    rho = spearman(val_err, metric)
    return -rho if higher_is_better else rho


def analyse(rows: Sequence[Mapping[str, Any]], resamples: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(rows)
    idx = rng.integers(0, n, size=(resamples, n))
    out: dict[str, Any] = {}
    for h in map(str, HORIZONS):
        v = np.array([r["val_err_cm"][h] for r in rows])
        out[h] = {}
        for m, hib in METRICS.items():
            y = np.array([r[m] for r in rows])
            point = signed_spearman(v, y, hib)
            boot = []
            for b in idx:
                if len(set(b.tolist())) < 3 or np.ptp(v[b]) == 0 or np.ptp(y[b]) == 0:
                    continue
                boot.append(signed_spearman(v[b], y[b], hib))
            lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (float("nan"), float("nan"))
            out[h][m] = {"rho": point, "ci95": [float(lo), float(hi)], "resamples_used": len(boot)}
    return out


def within_share(rows: Sequence[Mapping[str, Any]], horizon: str = "10") -> list[dict]:
    """Inside each expert share with two or more seeds: is the lowest-error seed also the best-Spearman seed?"""
    groups: dict[float, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["expert_share"], []).append(r)
    res = []
    for share, g in sorted(groups.items()):
        if len(g) < 2:
            continue
        pick = min(g, key=lambda r: r["val_err_cm"][horizon])
        best = max(r["spearman"] for r in g)
        res.append({"expert_share": share, "models": [r["model"] for r in g], "picked_by_val_err": pick["model"],
                    "picked_spearman": pick["spearman"], "best_spearman": best,
                    "picked_is_best": pick["spearman"] == best,
                    "best_is_tied": sum(r["spearman"] == best for r in g) > 1})
    return res


def run(results: Path = RESULTS) -> dict:
    rows = collect(results)
    return _round({
        "description": "Held-out prediction error vs evaluator quality across the dose-study world models "
                       "(issue #457); benchmarks/val_loss_vs_fidelity.py, committed result files only",
        "validation_error": "open-loop T-block position error (cm) on held-out random-interaction episodes",
        "fidelity_setting": {"protocol": "matched", "start_states": 30, "policies": 10, "horizon": 150},
        "sign": "rho > 0 means lower validation error goes with a better evaluator",
        "bootstrap": {"resamples": 2000, "seed": 0, "level": 0.95, "over": "world models"},
        "models": rows,
        "correlation": analyse(rows),
        "within_share_h10": within_share(rows),
    })


def table(res: Mapping[str, Any]) -> str:
    lines = ["| Horizon (steps) | Spearman with physics | MMRV | Mean abs gap |", "| --- | --- | --- | --- |"]
    for h, cell in res["correlation"].items():
        parts = [f"{cell[m]['rho']:+.2f} [{cell[m]['ci95'][0]:+.2f}, {cell[m]['ci95'][1]:+.2f}]" for m in METRICS]
        lines.append(f"| {h} | " + " | ".join(parts) + " |")
    ws = res["within_share_h10"]
    hit = sum(w["picked_is_best"] for w in ws)
    tied = sum(w["picked_is_best"] and w["best_is_tied"] for w in ws)
    cells = [c for h in res["correlation"].values() for c in h.values()]
    zero_in = all(c["ci95"][0] <= 0 <= c["ci95"][1] for c in cells)
    finding = ("Finding: every interval contains zero, so on these models a lower validation error does not reliably "
               "mean a better evaluator." if zero_in else
               "Finding: some intervals exclude zero; read the table per horizon and metric.")
    lines += ["", finding, "", f"{len(res['models'])} world models. Values: rank correlation between validation error and the "
              "metric, signed so that positive means lower validation error goes with a better evaluator; "
              "95% bootstrap interval over models in brackets.", "",
              f"Inside an expert share, picking the seed with the lowest 10-step validation error picked the "
              f"seed with the best Spearman in {hit} of {len(ws)} shares "
              f"({', '.join(str(int(w['expert_share'] * 100)) + '%' for w in ws)}); in {tied} of them the best Spearman "
              f"was shared by two seeds.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--check", action="store_true", help="fail if the JSON or the doc block is out of date")
    a = p.parse_args(argv)
    res = run(a.results)
    new_json = json.dumps(res, indent=1, allow_nan=False) + "\n"
    doc = a.doc.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{a.doc} has no <!-- val-loss --> block")
        return 2
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/val_loss_vs_fidelity.py)")
            return 1
        print("validation loss vs fidelity: up to date")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    print(f"{len(res['models'])} world models -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
