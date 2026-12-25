# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rank Diffusion Policy checkpoints without any rollout, and compare with physics and a world model.

Two rollout-free scores that are often used to pick a checkpoint, both on held-out expert episodes that no
checkpoint was trained on (``training/generate_dataset.py --policy expert`` on unseen seeds):

* ``val_loss``: the denoising loss the policy was trained with (lower is better), with fixed noise and time
  steps so every checkpoint sees the same draws;
* ``action_error``: distance between the first executed action the policy samples and the expert's action
  (centimetres, lower is better), with a fixed sampling seed.

The ranking each score gives is compared with the physics ranking of the same checkpoints (true final coverage
from a committed result file) using the benchmark's Spearman and MMRV, next to the world model's ranking from
the same file. Lower-is-better scores are negated before ranking.

    python benchmarks/offline_checkpoint_ranking.py --data /tmp/expert_heldout --out offline_ranking.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts"))

from modo_sim.bench.metrics import mmrv, spearman  # noqa: E402
from modo_sim.policies.diffusion import DDPM, WORKSPACE, load_policy  # noqa: E402
from train_diffusion import SequenceDataset, load_episodes  # noqa: E402

KIT = "clickpclick/modo-fidelity-kit"


def kit_checkpoints() -> dict[str, Path]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(KIT, allow_patterns=["policies/dp_pusht_state_step*.pt"]))
    return {p.stem: p for p in sorted((root / "policies").glob("dp_pusht_state_step*.pt"))}


def windows(data: Path, obs_horizon: int, pred_horizon: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All (observation history, raw future actions, current pusher position) windows of the held-out data."""
    eps = load_episodes(data, only_success=False)
    ds = SequenceDataset(eps, obs_horizon, pred_horizon, relative=False)
    obs, act = ds.obs.float(), ds.act.float()
    return obs, act, obs[:, -1, :2]


@torch.no_grad()
def val_loss(pol, obs, act, seed: int, batch: int = 2048) -> float:
    ddpm, g = DDPM(), torch.Generator().manual_seed(seed)
    target = act - (obs[:, -1:, :2] / WORKSPACE) if pol.relative else act
    x0_all = pol.act_norm.normalize(target)
    noise_all = torch.randn(x0_all.shape, generator=g)
    t_all = torch.randint(0, ddpm.n, (len(x0_all),), generator=g)
    tot = 0.0
    for i in range(0, len(x0_all), batch):
        x0, noise, t = x0_all[i:i + batch], noise_all[i:i + batch], t_all[i:i + batch]
        pred = pol.net(ddpm.add_noise(x0, noise, t), t, pol.cond(obs[i:i + batch]))
        tot += F.mse_loss(pred, noise, reduction="sum").item()
    return tot / x0_all.numel()


@torch.no_grad()
def action_error(pol, obs, act, seed: int, n: int, batch: int = 512) -> float:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(obs), generator=g)[:n]
    errs = []
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        a = pol.act(obs[j], DDPM(), 16, torch.Generator().manual_seed(seed + i))[:, 0]
        errs.append(((a - act[j, 0]) * WORKSPACE * 100).norm(dim=-1))  # normalised targets -> cm
    return float(torch.cat(errs).mean())


def reference(spec: str | dict, names: list[str]) -> tuple[dict, dict]:
    """True and world-model final coverage of each checkpoint in one result file (its own physics run)."""
    from make_leaderboard import load_scores

    rows = {r["policy"]: r for r in load_scores(spec) if r["policy"] in names}
    return {n: float(r["gt"]) for n, r in rows.items()}, {n: float(r["wm"]) for n, r in rows.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="held-out expert episodes (chunk_*/ folders)")
    ap.add_argument("--reference", nargs="+", default=["push_t/kaggle_run1_gpu.json", "push_t/fidelity_v01_wm_gpu_s1.json",
                             "push_t/fidelity_v01_wm_gpu_s2.json", "push_t/kaggle_run2_gpu.json#oracle"],
                    help="result files under research/results (file#key for a multi-model file); each is compared "
                         "with its own physics scores, on the kit's checkpoints only")
    ap.add_argument("--n-action", type=int, default=2000, help="windows sampled for the action error")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cks = kit_checkpoints()
    first = load_policy(next(iter(cks.values())))
    obs, act, _ = windows(args.data, first.To, first.Tp)
    print(f"{len(obs):,} held-out windows from {args.data}")
    scores = {}
    t0 = time.time()
    for name, path in cks.items():
        pol = load_policy(path).eval()
        scores[name] = {"val_loss": val_loss(pol, obs, act, args.seed),
                        "action_error_cm": action_error(pol, obs, act, args.seed, args.n_action)}
        print(f"[{time.time() - t0:6.0f}s] {name:28s} val_loss {scores[name]['val_loss']:.4f}  "
              f"action_error {scores[name]['action_error_cm']:.3f} cm")
    names = list(cks)
    out = {"held_out_windows": len(obs), "data": str(args.data), "seed": args.seed, "n_action": args.n_action,
           "scores": scores, "comparisons": []}
    neg = {k: -np.array([scores[n][k] for n in names]) for k in ("val_loss", "action_error_cm")}
    for ref in args.reference:
        spec = {"file": ref.split("#")[0], "key": ref.split("#")[1]} if "#" in ref else ref
        gt, wm = reference(spec, names)
        g, w = np.array([gt[n] for n in names]), np.array([wm[n] for n in names])
        out["comparisons"].append({
            "reference": ref, "n_policies": len(names),
            "true_final_coverage": dict(zip(names, g.round(4).tolist())),
            "spearman": {"model_in_file": spearman(g, w), "val_loss": spearman(g, neg["val_loss"]),
                         "action_error": spearman(g, neg["action_error_cm"])},
            "mmrv": {"model_in_file": mmrv(g, w), "val_loss": mmrv(g, neg["val_loss"]),
                     "action_error": mmrv(g, neg["action_error_cm"])}})
    out["ranking"] = {c["reference"]: c["spearman"] for c in out["comparisons"]}
    print(json.dumps(out["ranking"], indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
