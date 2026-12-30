# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Few-shot adaptation (issue #470): does fine-tuning on a few episodes of the evaluated policy fix the evaluator?

A world model's bias on a policy comes from data it never saw. This measures how many episodes of a held-out
policy remove it. For every shot count ``k`` (0, 5, 20 and 50 by default) the small CPU state ensemble
(``modo_sim.neural.ensemble_dynamics``) is fine-tuned from a base checkpoint on its own training data plus the
first ``k`` episodes of the held-out policy, then scored on that policy with Fidelity Protocol 1.0 on the dev start
states. ``k = 0`` is the control: the same fine-tuning steps on the base data only, so extra training alone is
not mistaken for adaptation.

The held-out episodes are collected in physics from training seeds (``--collect-first-seed``, below the dev seeds
200000 and never a test seed), so no evaluated start state is ever seen in fine-tuning. Reported per ``k``: the
policy's verdict agreement with physics (Cohen's kappa, false-fail and false-pass rates) and its mean coverage gap,
each with a 95% bootstrap interval over start states.

Every step is kept in ``--out-dir`` and reused when the command runs again with the same settings (collected
episodes, fine-tuned checkpoints, Fidelity results), so an interrupted study resumes.

    python training/train_ensemble_dynamics.py --data data/pusht_random --out runs/ens/ensemble.pt
    python benchmarks/few_shot_adaptation.py --base-ckpt runs/ens/ensemble.pt --base-data data/pusht_random \\
        --policy chase:0 --shots 0 5 20 50 --seeds 30 --out-dir runs/few_shot
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from modo_sim.bench.verdicts import verdict_agreement

DEV_FIRST_SEED = 200_000
SUCCESS = 0.95


def parse_policy(text: str) -> tuple:
    """``kind:arg`` (``chase:0``, ``cem:0.5``, ``expert:0.25``) or ``kind`` (``random``) to a policy spec tuple."""
    kind, _, arg = text.partition(":")
    return (kind, float(arg)) if arg else (kind,)


def fidelity_flag(spec: tuple) -> list[str]:
    """The fidelity.py flags that add this one policy to the pool."""
    flags = {"chase": "--chase-eps", "cem": "--cem-eps", "expert": "--expert-eps"}
    if spec[0] not in flags or len(spec) != 2:
        raise ValueError(f"held-out policy {spec}: use chase:<eps>, cem:<eps> or expert:<eps>")
    return [flags[spec[0]], str(spec[1])]


def policy_name(spec: tuple) -> str:
    return f"{spec[0]}_eps{spec[1]:g}"


def collect(spec: tuple, n: int, first_seed: int, out: Path, horizon: int = 150) -> list[Path]:
    """``n`` physics episodes of the policy as Modo episode files (state, delta action); existing files are kept."""
    if first_seed + n > DEV_FIRST_SEED:
        raise ValueError(f"collection seeds {first_seed}..{first_seed + n - 1} reach the dev start states "
                         f"({DEV_FIRST_SEED}+); choose a lower --collect-first-seed")
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth

    d = out / "chunk_000"
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(n):
        f = d / f"episode_{i:06d}.npz"
        files.append(f)
        if f.exists():
            continue
        states, _, _, deltas, _ = run_ground_truth(make_policy(spec), first_seed + i, horizon, context=1, n_frames=1)
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, state=states.astype(np.float32), action=deltas.astype(np.float32),
                            seed=first_seed + i)
        tmp.replace(f)
    return files


def _transitions(files: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for p in files:
        with np.load(p) as z:
            S, A = z["state"].astype(np.float32), z["action"].astype(np.float32)
        X.append(np.concatenate([S[:-1], A], 1))
        Y.append(S[1:] - S[:-1])
    return np.concatenate(X), np.concatenate(Y)


def fine_tune(base_ckpt: str | Path, base_data: str | Path, extra: Sequence[Path], out: Path, steps: int = 1000,
              batch: int = 256, lr: float = 3e-4, repeat: int = 10, seed: int = 0) -> Path:
    """Continue training the base ensemble on its data plus the extra episodes (repeated ``repeat`` times).

    The base checkpoint's input and output normalisation is kept, so the fine-tuned model reads states exactly as the
    base model does. Skipped when ``out`` exists.
    """
    if out.exists():
        return out
    from modo_sim.checkpoints import load_checkpoint, save_checkpoint
    from modo_sim.neural import ensemble_dynamics as ed

    torch, _ = ed._torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    st = load_checkpoint(base_ckpt)
    members = int(st["members"])
    model = ed.build_ensemble(members)
    model.load_state_dict(st["state_dict"])
    X, Y = ed.load_transitions(base_data)
    if extra:
        Xe, Ye = _transitions(extra)
        X, Y = np.concatenate([X] + [Xe] * repeat), np.concatenate([Y] + [Ye] * repeat)
    x_mu, x_sd, y_mu, y_sd = (np.asarray(st[k], np.float32) for k in ("x_mu", "x_sd", "y_mu", "y_sd"))
    Xn, Yn = torch.as_tensor((X - x_mu) / x_sd), torch.as_tensor((Y - y_mu) / y_sd)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    losses: list[float] = []
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(X), (members, batch)))
        mean, logvar = model(Xn[idx])
        nll = (((mean - Yn[idx]) ** 2) * torch.exp(-logvar) + logvar).mean()
        loss = nll + 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(nll.detach()))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.pt")
    save_checkpoint({"state_dict": model.state_dict(), "members": members, "x_mu": x_mu, "x_sd": x_sd,
                     "y_mu": y_mu, "y_sd": y_sd, "losses": losses, "fine_tuned_from": str(base_ckpt),
                     "extra_episodes": len(extra)}, tmp)
    tmp.replace(out)
    return out


def score(ckpt: Path, spec: tuple, seeds: int, out: Path, world_model: str, ckpt_env: str,
          runner: Callable[..., Any] = subprocess.run) -> Path:
    """Fidelity Protocol 1.0 of the held-out policy (plus random and hold) on dev start states; skipped if done."""
    if out.exists():
        return out
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "benchmarks" / "fidelity.py"), "--world-model", world_model,
           *fidelity_flag(spec), "--seeds", str(seeds), "--split", "dev", "--protocol", "1.0", "--out", str(out)]
    runner(cmd, check=True, env={**os.environ, ckpt_env: str(ckpt)})
    return out


def policy_verdicts(result: Mapping[str, Any], name: str, resamples: int = 1000, seed: int = 0) -> dict:
    """Kappa, false-fail and false-pass rates and mean coverage gap of one policy, with start-state intervals."""
    row = next((r for r in result["policies"] if r["policy"] == name), None)
    if row is None:
        raise ValueError(f"policy {name} not in the result")
    gt = np.asarray(row["gt_final_coverage_per_seed"], float)
    wm = np.asarray(row["wm_final_coverage_per_seed"], float)

    def stats(g: np.ndarray, w: np.ndarray) -> list[float]:
        v = verdict_agreement(g >= SUCCESS, w >= SUCCESS)
        return [np.nan if v[k] is None else float(v[k]) for k in ("kappa", "false_fail_rate", "false_pass_rate")] + \
            [float(np.mean(w - g))]

    keys = ("kappa", "false_fail_rate", "false_pass_rate", "mean_gap")
    point = stats(gt, wm)
    idx = np.random.default_rng(seed).integers(0, len(gt), (resamples, len(gt)))
    boot = np.array([stats(gt[b], wm[b]) for b in idx])
    out: dict[str, Any] = {"start_states": int(len(gt)), "true_pass_rate": float(np.mean(gt >= SUCCESS))}
    for j, k in enumerate(keys):
        col = boot[:, j][np.isfinite(boot[:, j])]
        out[k] = None if not np.isfinite(point[j]) else round(point[j], 4)
        out[k + "_ci95"] = ([round(float(np.percentile(col, 2.5)), 4), round(float(np.percentile(col, 97.5)), 4)]
                            if len(col) else None)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-ckpt", required=True, help="ensemble checkpoint (training/train_ensemble_dynamics.py)")
    p.add_argument("--base-data", required=True, help="the base model's training episodes")
    p.add_argument("--policy", default="chase:0", help="held-out policy: chase:<eps>, cem:<eps> or expert:<eps>")
    p.add_argument("--shots", type=int, nargs="+", default=[0, 5, 20, 50])
    p.add_argument("--collect-first-seed", type=int, default=100_000,
                   help="seeds of the fine-tuning episodes (must stay below the dev seeds 200000)")
    p.add_argument("--steps", type=int, default=1000, help="fine-tuning steps (the same for every k)")
    p.add_argument("--repeat", type=int, default=10, help="weight of the held-out episodes in the fine-tuning data")
    p.add_argument("--seeds", type=int, default=30, help="dev start states for scoring")
    p.add_argument("--world-model", default="state:modo_sim.bench.state_models:EnsembleStateWM")
    p.add_argument("--ckpt-env", default="MODO_ENSEMBLE_CKPT")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if any(k < 0 for k in a.shots) or 0 not in a.shots:
        p.error("--shots must be non-negative and include 0 (the control)")
    spec = parse_policy(a.policy)
    fidelity_flag(spec)
    name = policy_name(spec)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    episodes = collect(spec, max(a.shots), a.collect_first_seed, a.out_dir / "episodes")
    rows = []
    for k in sorted(a.shots):
        ck = fine_tune(a.base_ckpt, a.base_data, episodes[:k], a.out_dir / f"ckpt_k{k}.pt", steps=a.steps,
                       repeat=a.repeat)
        res = score(ck, spec, a.seeds, a.out_dir / f"fidelity_k{k}.json", a.world_model, a.ckpt_env)
        v = policy_verdicts(json.loads(res.read_text()), name)
        rows.append({"shots": k, **v})
        print(f"k={k:3d}  kappa {v['kappa']}  false-fail {v['false_fail_rate']}  mean gap {v['mean_gap']}")
    doc = {"description": "few-shot adaptation of the CPU state ensemble to a held-out policy (issue #470)",
           "policy": name, "base_ckpt": str(a.base_ckpt), "base_data": str(a.base_data),
           "collect_first_seed": a.collect_first_seed, "fine_tune_steps": a.steps, "repeat": a.repeat,
           "protocol": "1.0", "split": "dev", "start_states": a.seeds,
           "bootstrap": {"resamples": 1000, "seed": 0, "level": 0.95, "over": "start states"}, "rows": rows}
    (a.out_dir / "few_shot_adaptation.json").write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(f"wrote {a.out_dir / 'few_shot_adaptation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
