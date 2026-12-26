# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Compare two velocity channels on the same policies and start states: ranking and episode verdicts.

For each pair of result files (same world model, same pool, same start states, different ``--velocity``) it
reports Spearman, core Spearman, kappa and the false-fail rate under both channels, and the change in kappa
with a paired 95% interval: start states are resampled with replacement (1000 times, seed 0), every policy's
episode on a drawn start state stays with it, and kappa is recomputed under both channels on the same draw.
No rollouts are run.

    python benchmarks/velocity_channel_comparison.py --out research/results/analysis/velocity_channel_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import SUCCESS_COVERAGE, TRIVIAL_POLICIES, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement, verdicts_from_rows  # noqa: E402

R = ROOT / "research" / "results" / "push_t"
# (label, finite-difference file, controller-velocity file): Protocol 1.0 / v0.2 rollouts, mixed pool, dev 200000+
PAIRS = [
    ("physics oracle", "fidelity_oracle_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92a.json",
     "fidelity_oracle_mixed_80seeds_p10_controller_velocity_kaggle_run91d.json"),
    ("large world model, 20% expert, seed 0", "fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
     "fidelity_wm_big_mix20_s0_mixed_80seeds_p10_controller_velocity_kaggle_run91a.json"),
    ("large world model, 20% expert, seed 1", "fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json",
     "fidelity_wm_big_mix20_s1_mixed_80seeds_p10_controller_velocity_kaggle_run91b.json"),
    ("large world model, 20% expert, seed 2", "fidelity_wm_big_mix20_s2_mixed_80seeds_p10_diff_velocity_paired_kaggle_run92b.json",
     "fidelity_wm_big_mix20_s2_mixed_80seeds_p10_controller_velocity_kaggle_run91c.json"),
]
GT, WM = "gt_final_coverage_per_seed", "wm_final_coverage_per_seed"


def _passes(rows, key):
    return np.stack([np.asarray(r[key], float) >= SUCCESS_COVERAGE for r in rows])


def _summary(rows) -> dict:
    gt = np.array([r["gt_final_coverage"] for r in rows])
    wm = np.array([r["wm_final_coverage"] for r in rows])
    core = [i for i, r in enumerate(rows) if r["policy"] not in TRIVIAL_POLICIES]
    v = verdicts_from_rows(rows, GT, WM, SUCCESS_COVERAGE)
    return {"spearman": spearman(gt, wm), "core_spearman": spearman(gt[core], wm[core]), "kappa": v["kappa"],
            "kappa_ci95": v["ci95"]["kappa"], "false_fail_rate": v["false_fail_rate"],
            "false_pass_rate": v["false_pass_rate"]}


def compare(diff_file: str, ctrl_file: str, n_boot: int = 1000, seed: int = 0) -> dict:
    a = json.loads((R / diff_file).read_text())["policies"]
    b = json.loads((R / ctrl_file).read_text())["policies"]
    names = [r["policy"] for r in a]
    if names != [r["policy"] for r in b]:
        raise ValueError(f"{diff_file} and {ctrl_file} have different policy pools")
    Ga, Wa, Gb, Wb = _passes(a, GT), _passes(a, WM), _passes(b, GT), _passes(b, WM)
    # The two files must cover the same start states. Their physics episodes can still differ for stochastic
    # policies when the runs used different code or library versions (Diffusion Policy sampling); count them.
    ga = np.stack([np.asarray(r[GT], float) for r in a])
    gb = np.stack([np.asarray(r[GT], float) for r in b])
    if ga.shape != gb.shape:
        raise ValueError(f"{diff_file} and {ctrl_file} cover different numbers of start states")
    n = Ga.shape[1]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ka = verdict_agreement(Ga[:, idx].ravel(), Wa[:, idx].ravel())["kappa"]
        kb = verdict_agreement(Gb[:, idx].ravel(), Wb[:, idx].ravel())["kappa"]
        if ka is not None and kb is not None:
            deltas.append(kb - ka)
    sa, sb = _summary(a), _summary(b)
    return {"finite_difference": {"file": diff_file, **sa}, "controller": {"file": ctrl_file, **sb},
            "kappa_change": sb["kappa"] - sa["kappa"],
            "kappa_change_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            "n_boot_kept": len(deltas), "n_policies": len(names), "n_start_states": int(n),
            "physics_episodes_differing": int((np.abs(ga - gb) > 1e-9).sum()),
            "physics_verdicts_differing": int((Ga != Gb).sum()),
            "policies_with_differing_physics": [nm for nm, x, y in zip(names, ga, gb) if np.abs(x - y).max() > 1e-9]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    out = {"description": "Finite-difference vs controller-derived pusher velocity (block velocity by finite "
                          "difference in both), same policies and 80 dev start states. kappa_change_ci95: paired "
                          "start-state cluster bootstrap (1000 resamples, seed 0). For the oracle and seed 2 the finite-difference "
                          "files are runs 92a and 92b, rerun on the controller runs' cached physics (strictly "
                          "paired); for seeds 0 and 1 the earlier runs 79d and 79e already have identical physics. "
                          "physics_*_differing count physics episodes that differ between the two files.", "pairs": {}}
    for label, d, c in PAIRS:
        r = compare(d, c)
        out["pairs"][label] = r
        print(f"{label:40s} kappa {r['finite_difference']['kappa']:.2f} -> {r['controller']['kappa']:.2f} "
              f"(change {r['kappa_change']:+.2f} [{r['kappa_change_ci95'][0]:+.2f}, {r['kappa_change_ci95'][1]:+.2f}]); "
              f"Spearman {r['finite_difference']['spearman']:.3f} -> {r['controller']['spearman']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
