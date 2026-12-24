"""Episode verdicts beyond the main table: external latent world models and policy families.

1. External models (DINO-WM, JEPA-WM in their own pymunk Push-T, Kaggle runs 69a/69b). Their planner rarely
   reaches high coverage, so verdicts are scored at shared thresholds 0.3-0.6. Each model is shown next to
   its read-out ceiling: the same linear read-out applied to the true states, which bounds what any
   imagined rollout read through it can agree with.
2. Policy families on the mixed pool under v0.2 (runs 79d, 79e): verdict agreement of the scripted planner
   and Diffusion Policy separately.

    python benchmarks/verdict_breakdown.py --out research/results/analysis/verdict_breakdown.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modo_sim.bench.verdicts import _auroc, verdict_agreement

R = Path(__file__).resolve().parents[1] / "research" / "results"
EXTERNAL = ["external/fidelity_dino_wm_pusht_own_env_50seeds_kaggle_run69a.json",
            "external/fidelity_jepa_wm_pusht_own_env_50seeds_kaggle_run69b.json"]
FAMILY = ["push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
          "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json"]


def _family(name: str) -> str:
    if name.startswith("dp_"):
        return "diffusion_policy"
    if name.startswith("expert"):
        return "planner"
    return name


def external(path: Path, thresholds=(0.3, 0.4, 0.5, 0.6)) -> dict:
    d = json.loads(path.read_text())
    P = d["policies"]
    cov = lambda k: np.concatenate([np.asarray(p[k], dtype=float)[:, 0] for p in P])  # noqa: E731  (coverage, pose cost)
    g, w = cov("gt_per_seed"), cov("wm_per_seed")
    ro = cov("readout_oracle_per_seed") if "readout_oracle_per_seed" in P[0] else None
    out = {"file": str(path.relative_to(R.parents[1])), "world_model": d["summary"]["world_model"],
           "spearman": d["summary"]["spearman"], "n_episodes": int(g.size), "thresholds": {}}
    for t in thresholds:
        e = {"gt_pass_rate": float(np.mean(g >= t)), "model": verdict_agreement(g >= t, w >= t),
             "auroc": _auroc(w, g >= t)}
        if ro is not None:
            e["readout_ceiling"] = verdict_agreement(g >= t, ro >= t)
        out["thresholds"][str(t)] = e
    return out


def families(path: Path, threshold: float = 0.95) -> dict:
    d = json.loads(path.read_text())
    acc: dict = {}
    for p in d["policies"]:
        g, w = acc.setdefault(_family(p["policy"]), ([], []))
        g += p["gt_final_coverage_per_seed"]
        w += p["wm_final_coverage_per_seed"]
    out = {"file": str(path.relative_to(R.parents[1])), "families": {}}
    for k, (g, w) in acc.items():
        g, w = np.asarray(g), np.asarray(w)
        out["families"][k] = {"n_episodes": int(g.size), "gt_pass_rate": float(np.mean(g >= threshold)),
                              **verdict_agreement(g >= threshold, w >= threshold)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    res = {"external": [external(R / f) for f in EXTERNAL], "families": [families(R / f) for f in FAMILY]}
    f2 = lambda x: "  -  " if x is None else f"{x:5.2f}"  # noqa: E731
    for e in res["external"]:
        for t, v in e["thresholds"].items():
            m, c = v["model"], v.get("readout_ceiling", {})
            print(f"{e['world_model']:15s} t={t} pass {v['gt_pass_rate']:.2f} kappa {f2(m['kappa'])} "
                  f"FFR {f2(m['false_fail_rate'])} FPR {f2(m['false_pass_rate'])} | read-out kappa {f2(c.get('kappa'))}")
    for fr in res["families"]:
        for k, v in fr["families"].items():
            print(f"{Path(fr['file']).name[:44]} {k:17s} pass {v['gt_pass_rate']:.2f} kappa {f2(v['kappa'])} "
                  f"FFR {f2(v['false_fail_rate'])} FPR {f2(v['false_pass_rate'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=2))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
