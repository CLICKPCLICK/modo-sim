# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Policy-family held-out evaluation across result sets (issue #377): do rankings carry over to BC and PPO?

``benchmarks/family_holdout.py`` analyses one result file; this script applies a fixed design to the committed
PPO and BC pool results of several world models and adds cross-family pair agreement and family kappa.

The design is fixed before looking at the numbers (``DESIGN`` below): policies are grouped into families by name
(Diffusion Policy checkpoints, the scripted planner at graded noise, behaviour cloning, PPO; random and hold are
references and never held out). For every world-model result and every family F with at least two policies:

- **within-family Spearman**: ranking of F's own policies (world model against physics);
- **cross-family pair agreement**: over every pair of one policy in F and one non-reference policy outside F whose
  physics scores differ, the share the world model orders like physics. This is the leave-one-family-out question:
  is the held-out family placed correctly among the others?
- **Spearman without F / with F**: ranking over the non-reference pool without F, and with it added back;
- **family kappa**: verdict agreement on F's episodes alone.

Intervals: 95% start-state bootstrap intervals for pair agreement and family kappa; where one architecture has
several training seeds (the large model, seeds 0 to 2), their range is reported too. Results are dev-split only.
A LeRobot family is not included yet: no committed result scores one.

Outputs, written by this script only: ``research/results/analysis/family_crossrank.json`` and the generated block of
``docs/benchmark/family-crossrank.md``. ``--check`` fails if either is out of date.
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

from modo_sim.bench.metrics import SUCCESS_COVERAGE, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "family_crossrank.json"
DOC = ROOT / "docs" / "benchmark" / "family-crossrank.md"
BLOCK = re.compile(r"(<!-- family-crossrank -->\n)(.*?)(<!-- /family-crossrank -->)", re.S)
P = "push_t/"
DESIGN = {
    "families": {"dp_": "Diffusion Policy", "expert_": "scripted planner", "bc_": "behaviour cloning",
                 "ppo_": "PPO"},
    "references": ["random", "hold"],
    "min_family_size": 2,
    "threshold": SUCCESS_COVERAGE,
    "bootstrap": 1000,
    "bootstrap_seed": 0,
}
SETS = {
    "PPO pool (run 96a)": {
        "physics oracle": [P + "fidelity_ppo_family_oracle_mixed_30seeds_kaggle_run96a.json"],
        "kit model": [P + "fidelity_ppo_family_kit_mixed_30seeds_kaggle_run96a.json"],
    },
    "BC pool (runs 100a, 102f)": {
        "physics oracle": [P + "fidelity_bc_pool_oracle_30seeds_kaggle_run100a.json"],
        "kit model": [P + "fidelity_bc_pool_kit_30seeds_kaggle_run100a.json"],
        "large model, seeds 0-2": [P + f"fidelity_bc_pool_wm_big_mix20_s{s}_30seeds_kaggle_run102f.json"
                                   for s in range(3)],
    },
}


def family(name: str) -> str | None:
    """Family of a policy name, or None for a reference policy."""
    if name in DESIGN["references"]:
        return None
    for prefix, fam in DESIGN["families"].items():
        if name.startswith(prefix):
            return fam
    raise ValueError(f"policy {name!r} has no family in DESIGN")


def _pair_agreement(g: np.ndarray, w: np.ndarray, inside: np.ndarray, outside: np.ndarray) -> float:
    ok = n = 0
    for i in np.flatnonzero(inside):
        for j in np.flatnonzero(outside):
            dg = g[i] - g[j]
            if dg == 0:
                continue
            n += 1
            ok += int(np.sign(w[i] - w[j]) == np.sign(dg))
    return ok / n if n else float("nan")


def _rho(g, w) -> float:
    return spearman(g, w) if len(g) >= 3 and np.ptp(g) > 0 and np.ptp(w) > 0 else float("nan")


def family_scores(doc: dict) -> dict[str, Any]:
    names = [p["policy"] for p in doc["policies"]]
    fams = [family(n) for n in names]
    G = np.array([p["gt_final_coverage_per_seed"] for p in doc["policies"]], float)
    W = np.array([p["wm_final_coverage_per_seed"] for p in doc["policies"]], float)
    nonref = np.array([f is not None for f in fams])
    out: dict[str, Any] = {}
    rng = np.random.default_rng(DESIGN["bootstrap_seed"])
    boots = [rng.integers(0, G.shape[1], G.shape[1]) for _ in range(DESIGN["bootstrap"])]
    for F in sorted({f for f in fams if f is not None}):
        inside = np.array([f == F for f in fams])
        if inside.sum() < DESIGN["min_family_size"]:
            continue
        outside = nonref & ~inside

        def stats(idx):
            g, w = G[:, idx].mean(1), W[:, idx].mean(1)
            pa = _pair_agreement(g, w, inside, outside)
            v = verdict_agreement((G[inside][:, idx] >= DESIGN["threshold"]).ravel(),
                                  (W[inside][:, idx] >= DESIGN["threshold"]).ravel())
            return pa, (float("nan") if v["kappa"] is None else v["kappa"])

        pa, kap = stats(np.arange(G.shape[1]))
        bs = np.array([stats(b) for b in boots])

        def ci(c):
            v = bs[:, c][np.isfinite(bs[:, c])]
            return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None

        g, w = G.mean(1), W.mean(1)
        out[F] = {"policies": int(inside.sum()), "within_spearman": _rho(g[inside], w[inside]),
                  "cross_pair_agreement": pa, "cross_pair_agreement_ci95": ci(0),
                  "spearman_without": _rho(g[outside], w[outside]), "spearman_with": _rho(g[nonref], w[nonref]),
                  "family_kappa": kap, "family_kappa_ci95": ci(1)}
    return out


def _finite(x: Any) -> Any:
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 4)
    if isinstance(x, list):
        return [_finite(v) for v in x]
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    return x


def run(results: Path = RESULTS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for set_name, models in SETS.items():
        out[set_name] = {}
        for label, files in models.items():
            per = [family_scores(json.loads((results / f).read_text())) for f in files]
            row: dict[str, Any] = {"files": files, "families": per[0]}
            if len(per) > 1:   # several training seeds: mean, and the range over seeds
                fams: dict[str, Any] = {}
                for F in per[0]:
                    fams[F] = {}
                    for k in ("within_spearman", "cross_pair_agreement", "spearman_without", "spearman_with",
                              "family_kappa"):
                        v = np.array([p[F][k] for p in per], float)
                        v = v[np.isfinite(v)]
                        fams[F][k] = float(v.mean()) if len(v) else float("nan")
                        fams[F][k + "_seed_range"] = [float(v.min()), float(v.max())] if len(v) else None
                    fams[F]["policies"] = per[0][F]["policies"]
                row["families"] = fams
                row["per_seed"] = per
            out[set_name][label] = row
    return _finite({"note": "Generated by benchmarks/family_crossrank.py from committed results; do not edit.",
                    "design": DESIGN, "sets": out})


def _f(x: Any, ci: Any = None) -> str:
    if x is None:
        return "–"
    s = f"{x:.2f}"
    if ci:
        s += f" [{ci[0]:.2f}, {ci[1]:.2f}]"
    return s


def table(res: dict[str, Any]) -> str:
    lines = []
    for set_name, models in res["sets"].items():
        lines += [f"**{set_name}**", "",
                  "| World model | Held-out family | Policies | Within-family Spearman | Cross-family pair agreement "
                  "| Spearman without / with | Family kappa |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for label, row in models.items():
            for F, s in row["families"].items():
                pa = _f(s["cross_pair_agreement"], s.get("cross_pair_agreement_ci95") or
                        s.get("cross_pair_agreement_seed_range"))
                kp = _f(s["family_kappa"], s.get("family_kappa_ci95") or s.get("family_kappa_seed_range"))
                lines.append(f"| {label} | {F} | {s['policies']} | {_f(s['within_spearman'])} | {pa} | "
                             f"{_f(s['spearman_without'])} / {_f(s['spearman_with'])} | {kp} |")
        lines.append("")
    return "\n".join(lines)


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
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/family_crossrank.py)")
            return 1
        print("family cross-rank: up to date")
        return 0
    OUT.write_text(new_json, encoding="utf-8")
    DOC.write_text(new_doc, encoding="utf-8")
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
