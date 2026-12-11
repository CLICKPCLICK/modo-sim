"""Do a world model's own warning signals predict where it is wrong?

Hansen & Wang (2026, "Hallucination in World Models is Predictable and Preventable") propose
signals that a world model can compute without ground truth. This script computes three of
them for Modo's World Model v0 during 50-step open-loop rollouts and checks each against the
true T-block error measured with MuJoCo ground truth:

1. round-trip error: probe(z) vs probe(encode(decode(z))) for the imagined latent z, in cm;
2. ensemble disagreement: standard deviation of the T-block position across dynamics models
   trained with different seeds on the same autoencoder, in cm;
3. inverse-action inconsistency: an inverse model trained on real latent pairs (z_t, z_t+1)
   recovers the action from each imagined step; the error is its distance to the action given.

For each signal it reports the Spearman correlation with the true error, pooled over all
(window, step) pairs and at fixed horizons, plus the AUROC for flagging steps whose true error
exceeds a threshold. Two evaluation sets: held-out random-interaction windows (the training
distribution) and scripted-expert windows (policy-visited states the models never saw).

    python benchmarks/eval_hallucination.py --models runs/wm_cpu/wm.pt runs/wm_rand_s1/wm.pt runs/wm_rand_s2/wm.pt \
        --cache runs/wm_cpu/cache_64.npz --expert-data data/hf/pusht_expert --out results/hallucination_signals_cpu.json

The first model is the one whose error is predicted; all of them form the ensemble.
Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from modo_sim.data import load_episode
from modo_sim.neural.world_model import ModoWorldModel, preprocess_frames, to_tensor


class InverseModel(nn.Module):
    """(z_t, z_t+1) -> a_t, a small conv net on the latent grid."""

    def __init__(self, c: int, action_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * c, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, action_dim))

    def forward(self, z0, z1):
        return self.net(torch.cat([z0, z1], 1))


@torch.no_grad()
def encode(model: ModoWorldModel, frames_u8: np.ndarray, bs: int = 512) -> torch.Tensor:
    return torch.cat([model.encoder(to_tensor(torch.from_numpy(frames_u8[i:i + bs]))) for i in range(0, len(frames_u8), bs)])


def windows(starts: np.ndarray, eps, length: int) -> np.ndarray:
    return np.array([i for e in eps for i in range(starts[e], starts[e + 1] - length + 1)])


def train_inverse(z: torch.Tensor, actions: torch.Tensor, starts: np.ndarray, eps, steps: int, seed: int) -> InverseModel:
    idx = windows(starts, eps, 2)
    inv = InverseModel(z.shape[1])
    opt = torch.optim.AdamW(inv.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        b = torch.from_numpy(rng.choice(idx, 256))
        loss = ((inv(z[b], z[b + 1]) - actions[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"  inverse model step {step}/{steps}  mse {loss.item():.4f}", flush=True)
    return inv.eval()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def signals_for_set(models, inv, z, frames_states, actions, starts, eps, horizon: int, n_windows: int, seed: int):
    m0 = models[0]
    K = m0.cfg.context
    idx_all = windows(starts, eps, K + horizon)
    rng = np.random.default_rng(seed)
    chosen = torch.from_numpy(rng.choice(idx_all, min(n_windows, len(idx_all)), replace=False))
    out = {k: [] for k in ("true", "roundtrip", "ensemble", "inverse")}
    for i in range(0, len(chosen), 32):
        b = chosen[i:i + 32]
        idx = b[:, None] + torch.arange(K + horizon)[None]
        zc, a = z[idx], actions[idx]
        a_ctx, a_fut = a[:, :K - 1], a[:, K - 1:K - 1 + horizon]
        true = frames_states[idx][:, K:][..., 4:6]
        rolls = [m.rollout(zc[:, :K], a_ctx, a_fut) for m in models]
        poses = torch.stack([m.read_pose(r)[..., 2:4] for m, r in zip(models, rolls)])  # (M, B, H, 2)
        zr = rolls[0]
        out["true"].append(((poses[0] - true).norm(dim=-1) * 100).numpy())
        out["ensemble"].append((poses.std(0).norm(dim=-1) * 100).numpy())
        flat = zr.flatten(0, 1)
        z_rt = m0.encoder(m0.decoder(flat))
        rt = (m0.read_pose(flat)[..., 2:4] - m0.read_pose(z_rt)[..., 2:4]).norm(dim=-1) * 100
        out["roundtrip"].append(rt.view(len(b), horizon).numpy())
        prev = torch.cat([zc[:, K - 1:K], zr[:, :-1]], 1).flatten(0, 1)
        a_hat = inv(prev, flat).view(len(b), horizon, -1)
        out["inverse"].append((a_hat - a_fut).norm(dim=-1).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def score(sig: dict, horizons, threshold_cm: float) -> dict:
    true = sig["true"]
    res = {"n_windows": int(true.shape[0]), "true_t_err_cm_at": {str(h): float(true[:, h - 1].mean()) for h in horizons}}
    for name in ("roundtrip", "ensemble", "inverse"):
        s = sig[name]
        res[name] = {
            "spearman_pooled": spearman(s.ravel(), true.ravel()),
            "spearman_at": {str(h): spearman(s[:, h - 1], true[:, h - 1]) for h in horizons},
            f"auroc_err_gt_{threshold_cm:g}cm": auroc(s.ravel(), true.ravel() > threshold_cm),
            "mean_at": {str(h): float(s[:, h - 1].mean()) for h in horizons},
        }
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="cache_64.npz the first model was trained on")
    p.add_argument("--val-episodes", type=int, default=20)
    p.add_argument("--expert-data", type=Path, default=None)
    p.add_argument("--expert-episodes", type=int, default=30, help="taken from the END of the expert set")
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--windows", type=int, default=256)
    p.add_argument("--inverse-steps", type=int, default=3000)
    p.add_argument("--threshold-cm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/hallucination_signals.json"))
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_grad_enabled(False)
    t0 = time.perf_counter()

    models = [ModoWorldModel.load(m) for m in a.models]
    d = dict(np.load(a.cache))
    starts = d["starts"]
    n_ep = len(starts) - 1
    train_eps, val_eps = list(range(n_ep - a.val_episodes)), list(range(n_ep - a.val_episodes, n_ep))
    z = encode(models[0], d["frames"])
    actions = torch.from_numpy(d["actions"])
    states = torch.from_numpy(d["states"])
    print(f"encoded {len(z)} frames ({time.perf_counter() - t0:.0f} s); training the inverse model", flush=True)
    with torch.enable_grad():
        inv = train_inverse(z, actions, starts, train_eps, a.inverse_steps, a.seed)

    hs = [h for h in (5, 10, 25, 50) if h <= a.horizon]
    results = {"models": [str(m) for m in a.models], "horizon": a.horizon, "threshold_cm": a.threshold_cm}
    sig = signals_for_set(models, inv, z, states, actions, starts, val_eps, a.horizon, a.windows, a.seed)
    results["random_heldout"] = score(sig, hs, a.threshold_cm)

    if a.expert_data is not None:
        paths = sorted(a.expert_data.glob("chunk_*/episode_*.npz"))[-a.expert_episodes:]
        eps = [load_episode(pth) for pth in paths]
        fr = np.concatenate([preprocess_frames(e["rgb"], models[0].cfg.image_size) for e in eps])
        st = torch.from_numpy(np.concatenate([e["state"].astype(np.float32) for e in eps]))
        ac = torch.from_numpy(np.concatenate([np.concatenate([e["action"], np.zeros((1, 2))]).astype(np.float32) for e in eps]))
        es = np.cumsum([0] + [len(e["state"]) for e in eps])
        ze = encode(models[0], fr)
        sig_e = signals_for_set(models, inv, ze, st, ac, es, list(range(len(eps))), a.horizon, a.windows, a.seed)
        results["expert_unseen"] = score(sig_e, hs, a.threshold_cm)
        results["expert_unseen"]["source"] = f"last {len(eps)} episodes of {a.expert_data}"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
