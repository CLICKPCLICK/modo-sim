"""Can a world-model ensemble say which policy scores not to trust?

The Fidelity Benchmark measures each policy's scoring error (world-model coverage minus MuJoCo
coverage) because Modo has exact ground truth. A user of a world model does not. This script
asks whether ensemble disagreement, which needs no ground truth, predicts that error.

For every cached ground-truth episode (``benchmarks/fidelity.py --gt-cache``) it replays the
policy's own executed actions open-loop through each world model of an ensemble, then reports
per episode and per policy:

* ``disagreement_cm``: spread (std) of the models' predicted T-block positions, mean over the rollout
* ``cov_spread``: spread of the models' final coverage
* ``replay_err_cm``: the first model's true T-block error (needs ground truth; used only to score)
* ``one_sigma_coverage``: share of steps where the true error is within one ensemble std
  (68% for a calibrated Gaussian estimate)

and correlates per-policy disagreement with the per-policy scoring gap from fidelity result files.

    python benchmarks/policy_uncertainty.py --env-id ModoPushL-v0 --gt-cache runs/pushl_gt \
        --models runs/pushl_wm/wm.pt runs/pushl_wm_s1/wm.pt runs/pushl_wm_s2/wm.pt \
        --fidelity runs/pushl_mixed_wm.json --out results/policy_uncertainty_pushl.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_model_api import load_world_model  # noqa: E402

from modo_sim.env import scene_path  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def replay(wm, z) -> np.ndarray:
    """Open-loop replay of the executed delta actions; returns predicted poses aligned with states."""
    K = wm.context
    d = np.asarray(z["deltas"], np.float32)
    poses = list(wm.reset(z["frames"][:K], d[:K - 1].reshape(K - 1, 2), z["states"][:K] if wm.privileged else None))
    for t in range(K - 1, len(d)):
        poses.append(np.asarray(wm.step(d[t]), np.float32))
    return np.array(poses)


def parse(name: str) -> tuple[str, int]:
    m = re.match(r"(?:[A-Za-z]+-v\d+__)?(.+)__s(\d+)_h\d+_\w+\.npz$", name)
    if not m:
        raise ValueError(name)
    return m.group(1), int(m.group(2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--gt-cache", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True, help="world-model checkpoints; the first is scored")
    p.add_argument("--fidelity", type=Path, nargs="*", default=[],
                   help="fidelity result files of the first model (several: gaps are averaged)")
    p.add_argument("--max-seeds", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    torch.set_grad_enabled(False)
    backend = MujocoBackend(xml_path=scene_path(a.env_id))
    wms = [load_world_model(m, env_id=a.env_id) for m in a.models]
    files = sorted(f for f in a.gt_cache.glob("*.npz") if a.env_id == "ModoPushT-v0" or f.name.startswith(a.env_id))
    t0 = time.time()
    eps = []
    for i, f in enumerate(files):
        pol, seed = parse(f.name)
        if seed - 200_000 >= a.max_seeds:
            continue
        z = np.load(f)
        P = np.stack([replay(wm, z) for wm in wms])  # (M, T, pose)
        K = wms[0].context
        true = z["states"][K:P.shape[1], 4:6]
        xy = P[:, K:, 2:4]
        std = np.linalg.norm(xy.std(0), axis=-1) * 100
        err = np.linalg.norm(xy[0] - true, axis=-1) * 100
        covs = [backend.coverage_from_pose(q[-1, 2:4], float(np.arctan2(q[-1, 5], q[-1, 4])))[0] for q in P]
        eps.append({"policy": pol, "seed": seed, "disagreement_cm": float(std.mean()),
                    "replay_err_cm": float(err.mean()), "cov_spread": float(np.std(covs)),
                    "one_sigma_coverage": float((err <= std).mean())})
        if i % 40 == 0:
            print(f"{i}/{len(files)} episodes  {time.time() - t0:.0f}s", flush=True)

    ep_d = np.array([e["disagreement_cm"] for e in eps])
    ep_e = np.array([e["replay_err_cm"] for e in eps])
    by = defaultdict(list)
    for e in eps:
        by[e["policy"]].append(e)
    gaps = defaultdict(list)
    for f in a.fidelity:
        for r in json.loads(f.read_text())["policies"]:
            gaps[r["policy"]].append(r["wm_final_coverage"] - r["gt_final_coverage"])
    pols = []
    for name, es in sorted(by.items()):
        row = {"policy": name, "n": len(es)}
        for k in ("disagreement_cm", "replay_err_cm", "cov_spread", "one_sigma_coverage"):
            row[k] = float(np.mean([e[k] for e in es]))
        if name in gaps:
            row["score_gap"] = float(np.mean(gaps[name]))
        pols.append(row)
    res = {
        "env_id": a.env_id, "models": a.models, "fidelity_files": [str(f) for f in a.fidelity],
        "n_episodes": len(eps),
        "episode_level": {"spearman_disagreement_vs_replay_err": spearman(ep_d, ep_e),
                          "one_sigma_coverage": float(np.mean([e["one_sigma_coverage"] for e in eps])),
                          "error_to_std_ratio_median": float(np.median(ep_e / np.maximum(ep_d, 1e-6)))},
        "policies": pols,
    }
    with_gap = [r for r in pols if "score_gap" in r]
    if len(with_gap) >= 4:
        d = np.array([r["disagreement_cm"] for r in with_gap])
        res["policy_level"] = {
            "n_policies": len(with_gap),
            "spearman_disagreement_vs_abs_gap": spearman(d, np.abs([r["score_gap"] for r in with_gap])),
            "spearman_disagreement_vs_replay_err": spearman(d, [r["replay_err_cm"] for r in with_gap]),
            "spearman_cov_spread_vs_abs_gap": spearman([r["cov_spread"] for r in with_gap],
                                                       np.abs([r["score_gap"] for r in with_gap])),
        }
    res["minutes"] = (time.time() - t0) / 60
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "policies"}, indent=2))
    for r in pols:
        print(f"  {r['policy']:<24} disagree {r['disagreement_cm']:.2f} cm  err {r['replay_err_cm']:.2f} cm  "
              f"gap {r.get('score_gap', float('nan')):+.3f}")


if __name__ == "__main__":
    main()
