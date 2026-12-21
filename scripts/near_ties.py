# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Where do ranking errors on the GPU track come from? Re-scores existing results on policy subsets.

The GPU track's ten Diffusion Policy checkpoints include six from 50k steps on whose true
coverage lies within 0.04 of each other. This script recomputes Spearman on (a) all policies,
(b) only well-separated policies (10k, 30k and 100k steps plus the references), and (c) only the
near-tied late checkpoints, for the 80-start-state results of runs 51, 52 and 60. No new rollouts.

    python scripts/near_ties.py --out research/results/push_t/gpu_track_near_ties_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from scipy.stats import spearmanr


def find_result(root, name: str) -> Path:
    """A result file by name anywhere under ``root`` (results are grouped by track in subfolders)."""
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]

FILES = {
    "oracle (run 51)": "fidelity_gpu_track_oracle_80seeds_kaggle_run51.json",
    "oracle with true velocities (run 60)": "fidelity_gpu_track_oracle_true_velocity_80seeds_kaggle_run60.json",
    "kit world model (run 52)": "fidelity_gpu_track_kit_wm_80seeds_kaggle_run52.json",
}
SEPARATED_STEPS = (10000, 30000, 100000)
LATE_FROM = 50000


def step(name: str) -> int | None:
    return int(name.rsplit("step", 1)[1]) if name.startswith("dp_") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "research" / "results"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out: dict = {
        "description": "Spearman of existing GPU-track results (80 start states) recomputed on policy subsets: all 12 policies; "
        "well-separated policies (Diffusion Policy at 10k, 30k and 100k steps, random, hold); and the six near-tied checkpoints "
        "from 50k steps on. No new rollouts; made by scripts/near_ties.py.",
        "models": {},
    }
    for label, fname in FILES.items():
        d = json.loads(find_result(args.results, fname).read_text())
        pol = {p["policy"]: p for p in d["policies"]}

        def rho(names: list[str]) -> float:
            return float(spearmanr([pol[n]["gt_final_coverage"] for n in names],
                                   [pol[n]["wm_final_coverage"] for n in names]).correlation)

        names = list(pol)
        separated = [n for n in names if step(n) is None or step(n) in SEPARATED_STEPS]
        late = [n for n in names if step(n) is not None and step(n) >= LATE_FROM]
        late_true = [pol[n]["gt_final_coverage"] for n in late]
        out["models"][label] = {
            "file": fname,
            "spearman_all": round(rho(names), 3),
            "spearman_separated": round(rho(separated), 3),
            "spearman_late_checkpoints": round(rho(late), 3),
            "late_checkpoints_true_coverage_range": [round(min(late_true), 3), round(max(late_true), 3)],
        }
        print(label, out["models"][label])
    m = out["models"]
    out["note"] = (
        "On well-separated policies both oracles rank perfectly (Spearman "
        f"{m['oracle (run 51)']['spearman_separated']:.2f} and {m['oracle with true velocities (run 60)']['spearman_separated']:.2f}), "
        f"and the kit world model reaches {m['kit world model (run 52)']['spearman_separated']:.2f}. All of the oracle's errors are among the six "
        "checkpoints from 50k steps on, whose true coverage spans only "
        f"{m['oracle (run 51)']['late_checkpoints_true_coverage_range'][0]:.2f} to {m['oracle (run 51)']['late_checkpoints_true_coverage_range'][1]:.2f}: "
        "the GPU track's oracle ceiling comes from near-tied policies, not from the oracle's physics or its velocity estimate."
    )
    print(out["note"])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
