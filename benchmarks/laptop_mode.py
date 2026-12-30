# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Laptop mode (issue #483): how far does a small benchmark agree with the full one when it ranks world models?

A quick run helps only if its numbers mean something. This takes the committed Push-T track with the most scored
world models (the mixed pool of 10 policies, 80 start states from seed 200000, Protocol 1.0) and asks: if each model
had been scored on only ``k`` policies and the first ``n`` start states, would the models come out in the same
order as on the full track?

* **Which policies.** Chosen from the physics oracle only, never from a world model's predictions: the policies
  are sorted by their true mean coverage, and ``k`` of them are taken at evenly spaced places in that order, so the
  subset keeps the spread from the weakest to the strongest policy.
* **Which start states.** The first ``n``, as ``modo-eval --seeds n`` uses them.
* **Score.** A model's Spearman between true and imagined mean coverage over the chosen policies and start states.
* **Agreement.** Across all world models of the track: the Spearman and Kendall tau-b between the models' quick
  and full scores, whether the best full-track model is also best on the quick subset, and the largest change of a
  model's score. The episode count is ``k x n`` per model (physics and imagination each), against ``10 x 80``.

Outputs are written by this script only: ``research/results/analysis/laptop_mode.json`` and the generated block of
``docs/benchmark/laptop-mode.md``. ``--check`` fails if either is out of date.

    python benchmarks/laptop_mode.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import kendall_tau_b, spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "laptop_mode.json"
DOC = ROOT / "docs" / "benchmark" / "laptop-mode.md"
BLOCK = re.compile(r"(<!-- laptop-mode -->\n)(.*?)(<!-- /laptop-mode -->)", re.S)
ORACLE = "push_t/fidelity_oracle_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92a.json"
TRACK = {"env_id": "ModoPushT-v0", "first_seed": 200000, "start_states": 80, "horizon": 150, "protocol": "1.0"}
POLICY_COUNTS = (4, 5, 6, 10)
SEED_COUNTS = (5, 10, 15, 20, 30, 80)


def load_track(root: Path) -> list[dict[str, Any]]:
    """Every committed result on the track: label, file and per-policy per-start-state true and imagined coverage."""
    models = []
    for f in sorted(root.rglob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("summary"), dict) or not isinstance(d.get("policies"), list):
            continue
        s = d["summary"]
        pol = d["policies"]
        if not pol or not all(isinstance(r, dict) and "gt_final_coverage_per_seed" in r
                              and "wm_final_coverage_per_seed" in r for r in pol):
            continue
        n = len(pol[0]["gt_final_coverage_per_seed"])
        if ((s.get("env_id") or "ModoPushT-v0") != TRACK["env_id"] or s.get("first_seed") != TRACK["first_seed"]
                or n != TRACK["start_states"] or s.get("horizon") != TRACK["horizon"]
                or str(s.get("protocol")) != TRACK["protocol"] or len(pol) != 10):
            continue
        models.append({"file": f.relative_to(root).as_posix(),
                       "gt": {r["policy"]: np.asarray(r["gt_final_coverage_per_seed"], float) for r in pol},
                       "wm": {r["policy"]: np.asarray(r["wm_final_coverage_per_seed"], float) for r in pol}})
    return models


def choose_policies(oracle: dict[str, Any], k: int) -> list[str]:
    """``k`` policies at evenly spaced places in the oracle's true-coverage order (ties broken by name)."""
    order = sorted(oracle["gt"], key=lambda p: (float(np.mean(oracle["gt"][p])), p))
    if k >= len(order):
        return sorted(order)
    idx = np.unique(np.round(np.linspace(0, len(order) - 1, k)).astype(int))
    return sorted(order[i] for i in idx)


SCORES = {"spearman": 0.05, "mean_abs_gap": 0.02}   # score -> gap between two models that counts as clear


def model_score(m: dict[str, Any], policies: list[str], n: int, score: str = "spearman") -> float:
    """A model's score over ``policies`` and the first ``n`` start states, higher is better: the Spearman between
    true and imagined mean coverage, or minus the mean absolute gap between them."""
    g = np.array([float(np.mean(m["gt"][p][:n])) for p in policies])
    w = np.array([float(np.mean(m["wm"][p][:n])) for p in policies])
    return float(spearman(g, w)) if score == "spearman" else -float(np.mean(np.abs(g - w)))


def clear_pairs_kept(full: np.ndarray, quick: np.ndarray, gap: float) -> tuple[int, float | None]:
    """Pairs of models whose full scores differ by at least ``gap``, and the share the quick run orders the same."""
    pairs = [(i, j) for i in range(len(full)) for j in range(i + 1, len(full)) if abs(full[i] - full[j]) >= gap]
    if not pairs:
        return 0, None
    return len(pairs), float(np.mean([np.sign(full[i] - full[j]) == np.sign(quick[i] - quick[j]) for i, j in pairs]))


def agreement(full: np.ndarray, quick: np.ndarray) -> dict[str, Any]:
    """How well the quick scores reproduce the full scores across models (NaN scores rank last)."""
    f = np.where(np.isnan(full), -1.0, full)
    q = np.where(np.isnan(quick), -1.0, quick)
    best_full = set(np.flatnonzero(f == f.max()))
    return {"spearman": float(spearman(f, q)), "kendall_tau_b": float(kendall_tau_b(f, q)),
            "best_model_kept": bool(int(np.argmax(q)) in best_full),
            "max_score_change": float(np.max(np.abs(f - q))), "undefined_quick_scores": int(np.isnan(quick).sum())}


def run(root: Path = RESULTS) -> dict[str, Any]:
    models = load_track(root)
    oracle = next((m for m in models if m["file"] == ORACLE), None)
    if oracle is None:
        raise SystemExit(f"{ORACLE} is not on the track; the policy subset is chosen from it")
    all_policies = sorted(oracle["gt"])
    full = np.array([model_score(m, all_policies, TRACK["start_states"]) for m in models])
    full_by = {sc: np.array([model_score(m, all_policies, TRACK["start_states"], sc) for m in models]) for sc in SCORES}
    rows = []
    for k in POLICY_COUNTS:
        pols = choose_policies(oracle, k)
        for n in SEED_COUNTS:
            if k == len(all_policies) and n == TRACK["start_states"]:
                continue
            quick = np.array([model_score(m, pols, n) for m in models])
            row = {"policies": pols, "n_policies": len(pols), "start_states": n,
                   "episodes_share": len(pols) * n / (len(all_policies) * TRACK["start_states"]),
                   **agreement(full, quick), "clear_pairs": {}}
            for sc, gap in SCORES.items():
                q = np.array([model_score(m, pols, n, sc) for m in models])
                n_pairs, kept = clear_pairs_kept(full_by[sc], q, gap)
                row["clear_pairs"][sc] = {"min_gap": gap, "pairs": n_pairs, "kept": kept}
            rows.append(row)
    return {"note": "Generated by benchmarks/laptop_mode.py from the committed Fidelity results; do not edit.",
            "track": {**TRACK, "policies": all_policies}, "oracle": ORACLE,
            "models": [{"file": m["file"], "full_spearman": None if np.isnan(s) else float(s)}
                       for m, s in zip(models, full)],
            "subsets": _round(rows)}


def _round(x: Any, digits: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    return x


def recommended(res: dict[str, Any], threshold: float = 0.9) -> dict[str, Any] | None:
    """The subset with the fewest episodes whose cross-model Spearman reaches ``threshold`` and keeps the best model."""
    ok = [r for r in res["subsets"] if r["spearman"] >= threshold and r["best_model_kept"]]
    return min(ok, key=lambda r: (r["episodes_share"], -r["spearman"])) if ok else None


def table(res: dict[str, Any]) -> str:
    lines = [f"World models on the track: {len(res['models'])}. Full track: {len(res['track']['policies'])} policies "
             f"x {res['track']['start_states']} start states.", "",
             "| Policies | Start states | Share of episodes | Spearman (quick vs full) | Kendall tau-b | Best model kept "
             "| Largest score change | Clear pairs kept, Spearman score | Clear pairs kept, gap score |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def _cp(r: dict, sc: str) -> str:
        c = r["clear_pairs"][sc]
        return "n/a" if c["kept"] is None else f"{100 * c['kept']:.0f}% of {c['pairs']}"

    for r in res["subsets"]:
        lines.append(f"| {r['n_policies']} | {r['start_states']} | {100 * r['episodes_share']:.1f}% | "
                     f"{r['spearman']:.2f} | {r['kendall_tau_b']:.2f} | {'yes' if r['best_model_kept'] else 'no'} | "
                     f"{r['max_score_change']:.2f} | {_cp(r, 'spearman')} | {_cp(r, 'mean_abs_gap')} |")
    rec = recommended(res)
    lines.append("")
    if rec:
        lines.append(f"Smallest subset with Spearman at least 0.90 that keeps the best model: **{rec['n_policies']} "
                     f"policies x {rec['start_states']} start states** ({100 * rec['episodes_share']:.1f}% of the "
                     f"episodes; Spearman {rec['spearman']:.2f}, Kendall tau-b {rec['kendall_tau_b']:.2f}). "
                     f"Policies: {', '.join(rec['policies'])}.")
    else:
        lines.append("No subset reaches a Spearman of 0.90 while keeping the best model.")
    lines.append("")
    for k in sorted({r["n_policies"] for r in res["subsets"]}):
        rows = [r for r in res["subsets"] if r["n_policies"] == k and 10 <= r["start_states"] <= 30
                and r["clear_pairs"]["mean_abs_gap"]["kept"] is not None]
        if rows:
            kept = [r["clear_pairs"]["mean_abs_gap"]["kept"] for r in rows]
            lines.append(f"- {k} policies, 10 to 30 start states: {100 * min(kept):.0f}% to {100 * max(kept):.0f}% of "
                         f"the clearly different pairs (gap score) in the full track's order.")
    return "\n".join(lines) + "\n"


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
        print(f"{a.doc} has no <!-- laptop-mode --> block")
        return 2
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/laptop_mode.py)")
            return 1
        print("laptop mode: up to date")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    print(f"{len(res['models'])} models, {len(res['subsets'])} subsets -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
