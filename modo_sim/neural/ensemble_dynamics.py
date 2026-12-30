# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Baseline world model: a probabilistic ensemble of MLPs on states (PETS-style), with uncertainty (issue #118).

Each member predicts a Gaussian over the next 11-D state change from the state and the delta action (mean and
log variance, trained with the Gaussian negative log-likelihood on its own bootstrap sample of transitions).
Imagination uses the members' mean prediction, so a rollout is deterministic, and reports the members'
disagreement (standard deviation of their mean predictions of the block position, metres) as
``last_uncertainty`` after every step.

The benchmark adapter (``EnsembleDynamicsWM``) is not privileged: the start state comes from the context frames
through the standard pose reader (velocities by finite difference over the last two frames), as ``ReadoutOracle``
does.

    python training/train_ensemble_dynamics.py --data data/pusht_random --out runs/ensemble/ensemble.pt
    MODO_ENSEMBLE_CKPT=runs/ensemble/ensemble.pt modo-eval --world-model modo_sim.neural.ensemble_dynamics:EnsembleDynamicsWM
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_checkpoint, save_checkpoint

DT = 0.02


def _torch():
    import torch
    from torch import nn
    return torch, nn


def build_ensemble(members: int = 5, hidden: int = 200):
    torch, nn = _torch()

    class Ensemble(nn.Module):  # type: ignore[name-defined]  # torch is imported lazily
        """``members`` MLPs evaluated in parallel: (E, B, 13) -> mean, log variance (E, B, 11)."""

        def __init__(self):
            super().__init__()
            self.E = members

            def lin(i, o):
                w = torch.empty(members, i, o)
                for e in range(members):
                    nn.init.kaiming_uniform_(w[e].T, a=5 ** 0.5)
                return nn.Parameter(w), nn.Parameter(torch.zeros(members, 1, o))
            self.w1, self.b1 = lin(13, hidden)
            self.w2, self.b2 = lin(hidden, hidden)
            self.w3, self.b3 = lin(hidden, 22)
            self.max_logvar = nn.Parameter(torch.full((1, 1, 11), 0.5))
            self.min_logvar = nn.Parameter(torch.full((1, 1, 11), -10.0))

        def forward(self, x):
            act = nn.functional.silu
            h = act(torch.baddbmm(self.b1, x, self.w1))
            h = act(torch.baddbmm(self.b2, h, self.w2))
            out = torch.baddbmm(self.b3, h, self.w3)
            mean, logvar = out[..., :11], out[..., 11:]
            logvar = self.max_logvar - nn.functional.softplus(self.max_logvar - logvar)
            logvar = self.min_logvar + nn.functional.softplus(logvar - self.min_logvar)
            return mean, logvar

    return Ensemble()


def _npz_shape(path: Path, name: str) -> tuple[int, ...]:
    """Shape of one array in an ``.npz`` file, read from its header without loading the data."""
    import zipfile

    with zipfile.ZipFile(path) as zf, zf.open(f"{name}.npy") as fh:
        major, _ = np.lib.format.read_magic(fh)
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, _ = read(fh)
    return tuple(shape)


def load_transitions(data: str | Path, max_episodes: int | None = None):
    """(state, action) inputs (N, 13) and next-state changes (N, 11) from Modo episodes.

    The episodes are read twice: once for their lengths, then into arrays allocated once at full size, so peak
    memory is about the size of the result instead of twice it (issue #496). The result is the same as stacking the
    episodes one after another.
    """
    files = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not files:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    sizes = []
    for p in files:
        (n_s, d_s), (_, d_a) = _npz_shape(p, "state"), _npz_shape(p, "action")
        sizes.append((n_s - 1, d_s, d_a))
    total = sum(n for n, _, _ in sizes)
    d_s, d_a = sizes[0][1], sizes[0][2]
    X = np.empty((total, d_s + d_a), np.float32)
    Y = np.empty((total, d_s), np.float32)
    i = 0
    for p, (n, _, _) in zip(files, sizes):
        with np.load(p) as z:
            S, A = z["state"].astype(np.float32), z["action"].astype(np.float32)
        X[i:i + n, :d_s] = S[:-1]
        X[i:i + n, d_s:] = A
        Y[i:i + n] = S[1:] - S[:-1]
        i += n
    return X, Y


def train(data, out, members: int = 5, steps: int = 5000, batch: int = 256, lr: float = 1e-3,
          max_episodes: int | None = None, seed: int = 0, log=print, save_every: int = 0) -> dict:
    """Bootstrap-train the ensemble with the Gaussian NLL and save it; returns the training losses.

    With ``save_every`` > 0 a checkpoint is also kept every ``save_every`` steps as ``<out stem>_step<N>.pt`` next
    to ``out`` (for checkpoint-selection studies, issue #456); the final checkpoint is always ``out``.
    """
    torch, _ = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y = load_transitions(data, max_episodes)
    x_mu, x_sd = X.mean(0), X.std(0) + 1e-6
    y_mu, y_sd = Y.mean(0), Y.std(0) + 1e-6
    Xn = torch.as_tensor((X - x_mu) / x_sd)
    Yn = torch.as_tensor((Y - y_mu) / y_sd)
    boot = [rng.integers(0, len(X), len(X)) for _ in range(members)]     # one bootstrap sample per member
    model = build_ensemble(members)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    losses: list[float] = []
    out = Path(out)

    def _save(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint({"state_dict": model.state_dict(), "members": members, "x_mu": x_mu, "x_sd": x_sd,
                         "y_mu": y_mu, "y_sd": y_sd, "losses": list(losses)}, path)

    for i in range(steps):
        idx = torch.as_tensor(np.stack([b[rng.integers(0, len(b), batch)] for b in boot]))     # (E, B)
        mean, logvar = model(Xn[idx])
        nll = (((mean - Yn[idx]) ** 2) * torch.exp(-logvar) + logvar).mean()
        loss = nll + 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(nll.detach()))
        if (i + 1) % max(1, steps // 5) == 0:
            log(f"step {i + 1}/{steps} nll {np.mean(losses[-50:]):.4f}")
        if save_every > 0 and (i + 1) % save_every == 0 and i + 1 < steps:
            _save(out.with_name(f"{out.stem}_step{i + 1}{out.suffix}"))
    _save(out)
    return {"losses": losses}


class EnsembleDynamicsWM(WorldModelAPI):
    """PETS-style ensemble on states, started from the poses read from the context frames."""

    name = "ensemble_dynamics"
    context = 2

    def __init__(self, ckpt: str | Path | None = None) -> None:
        torch, _ = _torch()
        ckpt = ckpt or os.environ.get("MODO_ENSEMBLE_CKPT")
        if not ckpt:
            raise RuntimeError("set MODO_ENSEMBLE_CKPT to a checkpoint made by training/train_ensemble_dynamics.py")
        st = load_checkpoint(ckpt)
        self.model = build_ensemble(int(st["members"]))
        self.model.load_state_dict(st["state_dict"])
        self.model.eval()
        self.x_mu, self.x_sd, self.y_mu, self.y_sd = (np.asarray(st[k], np.float32)
                                                      for k in ("x_mu", "x_sd", "y_mu", "y_sd"))
        self.last_uncertainty = 0.0

    def reset(self, frames, actions, states=None):
        from modo_sim.bench.pose_reader import read_pose

        poses, prev = [], None
        for f in frames:
            prev = read_pose(np.asarray(f), prev)
            poses.append(prev)
        p = np.stack(poses)
        s = np.zeros(11, np.float32)
        s[[0, 1, 4, 5, 6, 7]] = p[-1]
        if len(p) >= 2:
            s[2:4] = (p[-1, :2] - p[-2, :2]) / DT
            s[8:10] = (p[-1, 2:4] - p[-2, 2:4]) / DT
            d = np.arctan2(p[-1, 5], p[-1, 4]) - np.arctan2(p[-2, 5], p[-2, 4])
            s[10] = np.arctan2(np.sin(d), np.cos(d)) / DT
        self.s = s
        self.last_uncertainty = 0.0
        return p

    def step(self, action):
        torch, _ = _torch()
        a = np.clip(np.asarray(action, np.float32).reshape(2), -1, 1)
        x = (np.concatenate([self.s, a]) - self.x_mu) / self.x_sd
        with torch.no_grad():
            mean, _ = self.model(torch.as_tensor(np.repeat(x[None, None], self.model.E, 0), dtype=torch.float32))
        deltas = mean[:, 0].numpy() * self.y_sd + self.y_mu                    # (E, 11)
        self.last_uncertainty = float(np.linalg.norm(deltas[:, 4:6].std(0)))
        nxt = self.s + deltas.mean(0)
        nxt[6:8] /= max(float(np.hypot(nxt[6], nxt[7])), 1e-6)
        self.s = nxt.astype(np.float32)
        return self.s[[0, 1, 4, 5, 6, 7]].copy()


__all__ = ["EnsembleDynamicsWM", "build_ensemble", "load_transitions", "train"]
