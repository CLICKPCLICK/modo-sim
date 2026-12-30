# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The CNN Diffusion Policy of Chi et al. (2023, arXiv:2303.04137) used by Modo's baselines.

``training/train_diffusion.py`` trains it; ``load_policy`` rebuilds a saved checkpoint for evaluation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from modo_sim.physics.mujoco_backend import MujocoBackend

WORKSPACE = MujocoBackend().workspace_limit  # position action 1.0 == this many metres


class Normalizer(nn.Module):
    """Min-max normalisation to [-1, 1] (as in the Diffusion Policy code)."""

    lo: torch.Tensor
    scale: torch.Tensor

    def __init__(self, data: torch.Tensor) -> None:
        super().__init__()
        flat = data.reshape(-1, data.shape[-1])
        lo, hi = flat.min(0).values, flat.max(0).values
        self.register_buffer("lo", lo)
        self.register_buffer("scale", (hi - lo).clamp_min(1e-4))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.lo) / self.scale * 2 - 1

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x + 1) / 2 * self.scale + self.lo


# ----------------------------------------------------------------------------- model


class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(8, cout), nn.Mish())

    def forward(self, x):
        return self.net(x)


class CondResBlock(nn.Module):
    """Two conv blocks with FiLM (scale, bias) conditioning in between."""

    def __init__(self, cin: int, cout: int, cond_dim: int) -> None:
        super().__init__()
        self.b1, self.b2 = ConvBlock(cin, cout), ConvBlock(cout, cout)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.b2(h * (1 + scale) + bias)
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, act_dim: int, cond_dim: int, dims=(128, 256, 512), t_emb: int = 128) -> None:
        super().__init__()
        self.t_emb = nn.Sequential(SinusoidalEmb(t_emb), nn.Linear(t_emb, 4 * t_emb), nn.Mish(), nn.Linear(4 * t_emb, t_emb))
        c = t_emb + cond_dim
        chans = [act_dim, *dims]
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
            last = i == len(dims) - 1
            self.down.append(nn.ModuleList([CondResBlock(a, b, c), CondResBlock(b, b, c),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        self.mid = nn.ModuleList([CondResBlock(dims[-1], dims[-1], c), CondResBlock(dims[-1], dims[-1], c)])
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(zip(reversed(dims[1:]), reversed(dims[:-1]))):
            self.up.append(nn.ModuleList([CondResBlock(2 * a, b, c), CondResBlock(b, b, c),
                                          nn.ConvTranspose1d(b, b, 4, 2, 1)]))
        self.out = nn.Sequential(ConvBlock(dims[0], dims[0]), nn.Conv1d(dims[0], act_dim, 1))

    def forward(self, x, t, cond):
        # x: (B, Tp, act_dim) -> conv over time
        x = x.transpose(1, 2)
        c = torch.cat([self.t_emb(t), cond], dim=-1)
        skips = []
        for r1, r2, ds in self.down:
            x = r2(r1(x, c), c)
            skips.append(x)
            x = ds(x)
        for m in self.mid:
            x = m(x, c)
        for r1, r2, us in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = us(r2(r1(x, c), c))
        return self.out(x).transpose(1, 2)


# ----------------------------------------------------------------------------- diffusion


class DDPM:
    """Epsilon-prediction DDPM with a squared-cosine schedule and DDIM sampling."""

    def __init__(self, n_train: int = 100) -> None:
        self.n = n_train
        steps = torch.arange(n_train + 1, dtype=torch.float64) / n_train
        abar = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.abar = torch.cumprod(1 - betas, 0).float()

    def add_noise(self, x0, noise, t):
        a = self.abar.to(x0.device)[t].view(-1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, cond, shape, n_infer: int = 16, generator=None):
        x = torch.randn(shape, generator=generator, device=cond.device)
        abar = self.abar.to(cond.device)
        ts = torch.linspace(self.n - 1, 0, n_infer).round().long()
        for i, t in enumerate(ts):
            eps = model(x, t.expand(shape[0]).to(cond.device), cond)
            a_t = abar[t]
            a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=cond.device)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x


POSE_IDX = (0, 1, 4, 5, 6, 7)   # in the 11-D state: pusher x, y; block x, y, cos yaw, sin yaw (no velocities)
STATE_DIM = 11


def pose_obs(states: np.ndarray) -> np.ndarray:
    """Pose-only observations: the 6 pose numbers of each 11-D state, plus any columns after the state (a goal)."""
    s = np.asarray(states)
    return np.concatenate([s[..., list(POSE_IDX)], s[..., STATE_DIM:]], axis=-1)


class DiffusionPolicy(nn.Module):
    def __init__(self, obs_norm: Normalizer, act_norm: Normalizer, obs_dim: int, act_dim: int,
                 obs_horizon: int, pred_horizon: int, action_horizon: int,
                 dims: tuple[int, ...] = (128, 256, 512), relative: bool = True) -> None:
        super().__init__()
        self.relative = relative
        self.pose_only = False   # True: observes pose_obs(state), never velocities (set from the checkpoint config)
        self.obs_norm, self.act_norm = obs_norm, act_norm
        self.To, self.Tp, self.Ta = obs_horizon, pred_horizon, action_horizon
        self.act_dim = act_dim
        self.net = ConditionalUnet1D(act_dim, obs_dim * obs_horizon, dims=tuple(dims))

    def observe(self, state: np.ndarray) -> np.ndarray:
        """One environment state (11-D, plus a goal on goal tasks) -> what this policy observes."""
        return pose_obs(state) if self.pose_only else np.asarray(state)

    def cond(self, obs):  # obs: (B, To, obs_dim)
        return self.obs_norm.normalize(obs).flatten(1)

    @torch.no_grad()
    def act(self, obs, ddpm: DDPM, n_infer: int = 16, generator=None):
        x = ddpm.sample(self.net, self.cond(obs), (obs.shape[0], self.Tp, self.act_dim), n_infer, generator)
        actions = self.act_norm.unnormalize(x)
        if self.relative:  # back to absolute targets around the current pusher position
            actions = actions + obs[:, -1:, :2] / WORKSPACE
        # Training windows start at the current step (see SequenceDataset), so the
        # first predicted action is the one to execute now.
        return actions[:, : self.Ta]


def load_policy(path: Path, device: str = "cpu") -> DiffusionPolicy:
    """Rebuild a saved policy (EMA weights + normalisers) from a checkpoint file."""
    from modo_sim.checkpoints import safe_load

    ck = safe_load(path, map_location=device)
    cfg = ck["config"]
    sd = ck["state_dict"]
    obs_dim, act_dim = sd["obs_norm.lo"].shape[0], sd["act_norm.lo"].shape[0]
    pol = DiffusionPolicy(Normalizer(torch.zeros(1, obs_dim)), Normalizer(torch.zeros(1, act_dim)), obs_dim, act_dim,
                          cfg["obs_horizon"], cfg["pred_horizon"], cfg["action_horizon"],
                          tuple(cfg.get("dims", (128, 256, 512))), not cfg.get("absolute", False))
    pol.load_state_dict(sd)
    pol.pose_only = bool(cfg.get("pose_only", False))
    return pol.to(device).eval()
