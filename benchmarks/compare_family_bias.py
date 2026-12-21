"""Compare how much several world models under- or over-rate each policy family.

Reads Fidelity Benchmark result files (``benchmarks/fidelity.py --out``) and prints, per file,
the ranking metrics plus the mean scoring bias (world-model coverage minus MuJoCo coverage)
for each policy family: Diffusion Policy checkpoints (``dp_*``), the scripted planner
(``expert_eps*``) and the references (``random``, ``hold``). A model whose bias is the same
for every family ranks families fairly; a gap between families is the family-dependent bias.

    python benchmarks/compare_family_bias.py research/results/fid_oracle.json research/results/fid_wm_*.json \
        --markdown --out research/results/family_bias_summary.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def family(policy: str) -> str:
    if policy.startswith("dp_"):
        return "diffusion"
    if policy.startswith("expert"):
        return "planner"
    return "reference"


def summarize(path: Path) -> dict:
    d = json.loads(path.read_text())
    bias: dict[str, list[float]] = {}
    for r in d["policies"]:
        bias.setdefault(family(r["policy"]), []).append(r["wm_final_coverage"] - r["gt_final_coverage"])
    s = d["summary"]
    fam = {k: float(np.mean(v)) for k, v in sorted(bias.items())}
    out = {
        "file": path.name,
        "n_policies": s["n_policies"],
        "spearman": s["spearman"],
        "mmrv": s["mmrv"],
        "mean_abs_gap": s["mean_abs_gap"],
        "bias_by_family": fam,
    }
    if "diffusion" in fam and "planner" in fam:
        out["planner_minus_diffusion_bias"] = fam["planner"] - fam["diffusion"]
    clean = [r for r in d["policies"] if r["policy"] == "expert_eps0"]
    if clean:
        out["expert_eps0_gt_wm"] = [clean[0]["gt_final_coverage"], clean[0]["wm_final_coverage"]]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--markdown", action="store_true", help="print a Markdown table")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    rows = [summarize(f) for f in a.files]
    if a.markdown:
        print("| File | Spearman | MMRV | Gap | Bias: diffusion | Bias: planner | Planner minus diffusion |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for r in rows:
            b = r["bias_by_family"]
            print(
                f"| {r['file']} | {r['spearman']:.2f} | {r['mmrv']:.3f} | {r['mean_abs_gap']:.3f} | "
                f"{b.get('diffusion', float('nan')):+.3f} | {b.get('planner', float('nan')):+.3f} | "
                f"{r.get('planner_minus_diffusion_bias', float('nan')):+.3f} |"
            )
    else:
        print(json.dumps(rows, indent=2))
    if a.out:
        a.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
