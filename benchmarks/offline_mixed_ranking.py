# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Can the rollout-free action error rank policies of different families? A test on the mixed pool.

``benchmarks/offline_checkpoint_ranking.py`` showed that, inside one Diffusion Policy family, the error of a
checkpoint's first action against an expert's action ranks checkpoints better than a world model. This script
asks the same score to rank the mixed-family pool of the benchmark: the five kit Diffusion Policy checkpoints
of the mixed track, the scripted planner at noise 0, 0.25 and 0.5, and the random and hold references.

Every policy is queried on the same held-out expert windows (episodes no checkpoint was trained on, made with
``training/generate_dataset.py --policy expert`` on unseen seeds) and its first action is compared with the
expert's recorded action, in centimetres. Diffusion Policy samples with a fixed seed; the planner replans from
each window's state (its noise has a fixed seed); random and hold act as in the benchmark. The ranking (lower
error = better) is compared with the physics ranking of the same pool in committed mixed-track result files, next
to each file's world model, on all ten policies and on the eight without random and hold ("core").

    python benchmarks/offline_mixed_ranking.py --data /tmp/b1/expert_heldout \\
        --out research/results/push_t/offline_mixed_ranking_heldout700000.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import offline_checkpoint_ranking as ocr  # noqa: E402

from modo_sim.bench.fidelity import make_policy  # noqa: E402
from modo_sim.bench.metrics import TRIVIAL_POLICIES, kendall_tau_b, mmrv, spearman  # noqa: E402
from modo_sim.policies.diffusion import WORKSPACE, load_policy  # noqa: E402

DP_STEPS = (10000, 30000, 50000, 70000, 90000)
SCRIPTED = (("expert", 0.0), ("expert", 0.25), ("expert", 0.5), ("random",), ("hold",))
REFERENCES = ("push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
              "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json",
              "push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json",
              "push_t/fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json")


def scripted_action_error(spec: tuple, obs: torch.Tensor, act: torch.Tensor, idx: torch.Tensor, seed: int) -> float:
    """Mean distance (cm) between a scripted policy's action on each window's last state and the expert's."""
    pol = make_policy(spec)
    pol.reset(seed)
    errs = []
    for j in idx.tolist():
        if hasattr(pol, "expert"):
            pol.expert.reset()  # plan from this window's state alone, as for every other query
        a = np.asarray(pol([obs[j, -1].numpy().astype(np.float64)]), np.float64)
        errs.append(np.linalg.norm((a - act[j, 0].numpy()) * WORKSPACE * 100))
    return float(np.mean(errs))


def ranking(names: list[str], true: dict, score: dict, lower_is_better: bool = True) -> dict:
    g = np.array([true[n] for n in names])
    s = np.array([-score[n] if lower_is_better else score[n] for n in names])
    return {"spearman": spearman(g, s), "kendall_tau_b": kendall_tau_b(g, s), "mmrv": mmrv(g, s)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="held-out expert episodes (chunk_*/ folders)")
    ap.add_argument("--n-action", type=int, default=2000, help="windows sampled for the action error")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None,
                    help="folder for one checkpoint file per policy; a stopped run resumes from it")
    ap.add_argument("--policies", nargs="*", default=None,
                    help="score only these policy names into --cache and stop (to split work across processes)")
    a = ap.parse_args(argv)

    cks = ocr.kit_checkpoints()
    dp = {f"dp_pusht_state_step{s}": cks[f"dp_pusht_state_step{s}"] for s in DP_STEPS}
    first = load_policy(next(iter(dp.values())))
    obs, act, _ = ocr.windows(a.data, first.To, first.Tp)
    idx = torch.randperm(len(obs), generator=torch.Generator().manual_seed(a.seed))[:a.n_action]
    print(f"{len(obs):,} held-out windows, {len(idx)} sampled")

    key = {"data": str(a.data), "seed": a.seed, "n_action": len(idx), "held_out_windows": len(obs)}
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)

    def cached(name, compute):
        f = a.cache / f"{name}.json" if a.cache else None
        if f is not None and f.exists():
            d = json.loads(f.read_text())
            if d["key"] == key:
                return d["action_error_cm"]
        v = compute()
        if f is not None:
            f.write_text(json.dumps({"key": key, "action_error_cm": v}) + "\n")
        return v

    jobs = [(n, lambda p=p: ocr.action_error(load_policy(p).eval(), obs, act, a.seed, a.n_action))
            for n, p in dp.items()]
    jobs += [(make_policy(s).name, lambda s=s: scripted_action_error(s, obs, act, idx, a.seed)) for s in SCRIPTED]
    if a.policies is not None:
        unknown = set(a.policies) - {n for n, _ in jobs}
        if unknown or not a.cache:
            raise ValueError(f"--policies needs --cache and known names; unknown: {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in a.policies]
    err, t0 = {}, time.time()
    for name, compute in jobs:
        err[name] = cached(name, compute)
        print(f"[{time.time() - t0:5.0f}s] {name:28s} {err[name]:.3f} cm", flush=True)
    if a.policies is not None:
        return 0

    names = list(err)
    core = [n for n in names if n not in TRIVIAL_POLICIES]
    from make_leaderboard import load_scores  # noqa: E402

    out = {"held_out_windows": len(obs), "data": str(a.data), "seed": a.seed, "n_action": len(idx),
           "action_error_cm": err, "comparisons": []}
    for ref in REFERENCES:
        rows = {r["policy"]: r for r in load_scores(ref)}
        missing = [n for n in names if n not in rows]
        if missing:
            raise ValueError(f"{ref} lacks {missing}")
        gt = {n: float(rows[n]["gt"]) for n in names}
        wm = {n: float(rows[n]["wm"]) for n in names}
        out["comparisons"].append({
            "reference": ref, "true_final_coverage": {n: round(gt[n], 4) for n in names},
            "all": {"action_error": ranking(names, gt, err), "model_in_file": ranking(names, gt, wm, False)},
            "core": {"action_error": ranking(core, gt, err), "model_in_file": ranking(core, gt, wm, False)}})
    for c in out["comparisons"]:
        print(f"{Path(c['reference']).name}: core Spearman action error {c['core']['action_error']['spearman']:.2f}"
              f", model {c['core']['model_in_file']['spearman']:.2f}; all {c['all']['action_error']['spearman']:.2f}"
              f" vs {c['all']['model_in_file']['spearman']:.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
