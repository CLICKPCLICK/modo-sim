# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Does a world model's bias follow its training data? Per-policy bias against policy strength, by expert dose.

For each committed expert-dose result (World Model v0, Push-T mixed pool of 10 policies, 30 start states, matched
protocol; random data, then 10, 20, 40, 60 and 80% expert episodes, three training seeds each) this script takes
every policy's signed bias, imagined minus physics final coverage, and fits a line of bias against the policy's
true score. The slope says whom the model favours:

- slope below 0: stronger policies are under-rated more (bias against good policies);
- slope near 0: bias does not depend on strength;
- slope above 0: stronger policies are over-rated more.

It also gives the mean bias of each family (scripted planner, Diffusion Policy) and, per file, a 95% start-state
spread over the three training seeds (these files keep per-policy means only). The question it tests (fixed before the numbers): random-data models under-rate
strong policies, and the slope rises towards 0 or above as expert data grows. Kill test: a slope that does not
rise with the dose.

Outputs, written by this script only: ``research/results/analysis/bias_vs_strength.json`` and the generated
block of ``docs/benchmark/bias-vs-strength.md``. ``--check`` fails if either is out of date.

    python benchmarks/bias_vs_strength.py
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

from modo_sim.bench.metrics import spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "bias_vs_strength.json"
DOC = ROOT / "docs" / "benchmark" / "bias-vs-strength.md"
BLOCK = re.compile(r"(<!-- bias-vs-strength -->\n)(.*?)(<!-- /bias-vs-strength -->)", re.S)
P = "push_t/"
DOSES: dict[int, list[str]] = {
    0: [P + f"fidelity_datamix_wm_random_s{s}.json" for s in range(3)],
    10: [P + f"fidelity_dose_wm_mix10_s{s}.json" for s in range(3)],
    20: [P + "fidelity_datamix_wm_expert20_s0.json", P + "fidelity_datamix_wm_expert20_s1.json",
         P + "fidelity_dose_wm_mix20_s2.json"],
    40: [P + f"fidelity_dose_wm_mix40_s{s}.json" for s in range(3)],
    60: [P + f"fidelity_dose_wm_mix60_s{s}.json" for s in range(3)],
    80: [P + f"fidelity_dose_wm_mix80_s{s}.json" for s in range(3)],
}
REFERENCES = ("random", "hold")
PHYSICS_TOL = 0.01   # the files were made with slightly different code versions; their physics agree to 0.004


def _slope(g: np.ndarray, b: np.ndarray) -> float:
    return float(np.polyfit(g, b, 1)[0]) if np.ptp(g) > 0 else float("nan")


def file_scores(doc: dict) -> dict[str, Any]:
    """Slope of bias against true score over all policies, and the mean bias of each family.

    These older result files keep only per-policy means, so there is no start-state bootstrap; the spread
    reported is the range over three training seeds.
    """
    names = [p["policy"] for p in doc["policies"]]
    g = np.array([p["gt_final_coverage"] for p in doc["policies"]], float)
    b = np.array([p["wm_final_coverage"] for p in doc["policies"]], float) - g

    def fam(prefix: str) -> float:
        return float(np.mean([x for n, x in zip(names, b) if n.startswith(prefix)]))

    nonref = np.array([n not in REFERENCES for n in names])
    return {"slope": _slope(g, b), "slope_without_references": _slope(g[nonref], b[nonref]),
            "bias_planner": fam("expert_"), "bias_diffusion_policy": fam("dp_"),
            "bias_references": float(np.mean([x for n, x in zip(names, b) if n in REFERENCES])),
            "physics": dict(zip(names, g.round(6).tolist()))}


def run(results: Path = RESULTS) -> dict[str, Any]:
    per_dose: dict[str, Any] = {}
    flat_dose, flat_slope = [], []
    physics: dict | None = None
    max_gap = 0.0
    for dose, files in DOSES.items():
        rows = []
        for f in files:
            s = file_scores(json.loads((results / f).read_text()))
            ph = s.pop("physics")
            if physics is None:
                physics = ph
            if set(ph) != set(physics):
                raise ValueError(f"{f}: another policy pool than the other files")
            gap = max(abs(ph[k] - physics[k]) for k in ph)
            if gap > PHYSICS_TOL:   # each file is compared with its own physics; this only checks the episodes match
                raise ValueError(f"{f}: physics scores differ by {gap:.4f}; not the same episodes")
            max_gap = max(max_gap, gap)
            rows.append({"file": f, **s})
            flat_dose.append(dose)
            flat_slope.append(s["slope"])
        summary = {}
        for k in ("slope", "slope_without_references", "bias_planner", "bias_diffusion_policy"):
            v = np.array([r[k] for r in rows], float)
            summary[k] = float(v.mean())
            summary[k + "_seed_range"] = [float(v.min()), float(v.max())]
        per_dose[str(dose)] = {"expert_percent": dose, "files": rows, **summary}
    rho = spearman(np.array(flat_dose, float), np.array(flat_slope, float))
    return _round({"note": "Generated by benchmarks/bias_vs_strength.py from committed results; do not edit.",
                   "question": "Do random-data models under-rate strong policies, with the slope rising to 0 or "
                               "above as expert data grows?",
                   "doses": per_dose, "spearman_dose_vs_slope": rho, "n_files": len(flat_slope),
                   "max_physics_difference_between_files": max_gap})


def _round(x: Any, digits: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    return x


def table(res: dict[str, Any]) -> str:
    lines = ["| Expert data | Slope, all 10 policies | Range over seeds | Slope, without random and hold | "
             "Range over seeds | Bias, scripted planner | Bias, Diffusion Policy |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for d in res["doses"].values():
        sr = d["slope_seed_range"]
        nr = d["slope_without_references_seed_range"]
        lines.append(f"| {d['expert_percent']}% | {d['slope']:+.3f} | [{sr[0]:+.3f}, {sr[1]:+.3f}] | "
                     f"{d['slope_without_references']:+.3f} | [{nr[0]:+.3f}, {nr[1]:+.3f}] | "
                     f"{d['bias_planner']:+.3f} | {d['bias_diffusion_policy']:+.3f} |")
    lines.append("")
    lines.append(f"Spearman between expert dose and slope over all {res['n_files']} files: "
                 f"{res['spearman_dose_vs_slope']:.2f}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    res = run()
    new_json = json.dumps(res, indent=1, allow_nan=False) + "\n"
    doc = DOC.read_text(encoding="utf-8")
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((OUT, new_json), (DOC, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/bias_vs_strength.py)")
            return 1
        print("bias vs strength: up to date")
        return 0
    OUT.write_text(new_json, encoding="utf-8")
    DOC.write_text(new_doc, encoding="utf-8")
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
