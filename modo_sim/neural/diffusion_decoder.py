# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Diffusion decoder for Modo World Model latents.

World Model v0 decodes latents with a deterministic conv decoder trained on mean
squared error. When the dynamics are uncertain, that decoder outputs the *average*
of the possible frames, which is a blur. A diffusion decoder instead samples one
sharp frame that is consistent with the latent.

The decoder is a small conditional U-Net that denoises a 64x64 frame given the
16x8x8 latent (upsampled and concatenated to the noisy image). It is trained on
latents of real frames from the frozen World Model v0 encoder. Latents are
corrupted with random Gaussian noise during training so the decoder also accepts
the slightly-off latents that the dynamics model produces during imagination.
Sampling uses deterministic DDIM with a handful of steps.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from typing import cast

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class DiffusionDecoderConfig:
    latent_channels: int = 16
    widths: tuple = (64, 128, 128)
    train_steps: int = 1000
    latent_noise_max: float = 0.15  # max std of noise added to conditioning latents in training


def _cosine_alphas(T: int) -> torch.Tensor:
    s = 0.008
    t = torch.linspace(0, T, T + 1) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    return abar[1:].clamp(1e-5, 0.9999)  # alpha_bar for t = 1..T


def _time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t.float()[:, None] * freq[None]
    return torch.cat([ang.sin(), ang.cos()], 1)


class _Res(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int) -> None:
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(temb)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        return self.skip(x) + self.c2(F.silu(h))


class DiffusionDecoder(nn.Module):
    abar: torch.Tensor
    """Predicts the noise in a noisy 64x64 frame, conditioned on a world-model latent."""

    def __init__(self, cfg: DiffusionDecoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or DiffusionDecoderConfig()
        w, tdim = list(cfg.widths), 4 * cfg.widths[0]
        self.temb = nn.Sequential(nn.Linear(w[0], tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(3 + cfg.latent_channels, w[0], 3, padding=1)
        self.down = nn.ModuleList()
        c = w[0]
        for i, wi in enumerate(w):
            self.down.append(nn.ModuleList([_Res(c, wi, tdim), _Res(wi, wi, tdim),
                                             nn.Conv2d(wi, wi, 3, stride=2, padding=1) if i < len(w) - 1 else nn.Identity()]))
            c = wi
        self.mid = nn.ModuleList([_Res(c, c, tdim), _Res(c, c, tdim)])
        self.up = nn.ModuleList()
        for i, wi in reversed(list(enumerate(w))):
            self.up.append(nn.ModuleList([_Res(c + wi, wi, tdim), _Res(wi + wi, wi, tdim),
                                           nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity()]))
            c = wi
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(cast(nn.Conv2d, self.out[-1]).weight)
        nn.init.zeros_(cast(torch.Tensor, cast(nn.Conv2d, self.out[-1]).bias))
        self.register_buffer("abar", _cosine_alphas(cfg.train_steps))

    def forward(self, x_t, t, z):
        temb = self.temb(_time_embedding(t, self.cfg.widths[0]))
        cond = F.interpolate(z, size=x_t.shape[-2:], mode="bilinear", align_corners=False)
        h = self.inp(torch.cat([x_t, cond], 1))
        skips = []
        for r1, r2, ds in self.down:
            h = r1(h, temb)
            skips.append(h)
            h = r2(h, temb)
            skips.append(h)
            h = ds(h)
        for r in self.mid:
            h = r(h, temb)
        for r1, r2, us in self.up:
            h = r1(torch.cat([h, skips.pop()], 1), temb)
            h = r2(torch.cat([h, skips.pop()], 1), temb)
            h = us(h)
        return self.out(h)

    # -- training -----------------------------------------------------------------
    def loss(self, x0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """x0: frames in [-1, 1] (B, 3, 64, 64); z: clean latents (B, C, 8, 8)."""
        B = x0.shape[0]
        sigma = torch.rand(B, 1, 1, 1, device=z.device) * self.cfg.latent_noise_max
        z = (z + sigma * torch.randn_like(z)).clamp(-1, 1)
        t = torch.randint(0, self.cfg.train_steps, (B,), device=x0.device)
        ab = self.abar[t][:, None, None, None]
        eps = torch.randn_like(x0)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(self(x_t, t, z), eps)

    # -- sampling -----------------------------------------------------------------
    @torch.no_grad()
    def sample(self, z: torch.Tensor, steps: int = 10, seed: int | None = 0) -> torch.Tensor:
        """Deterministic DDIM from pure noise. z: (B, C, 8, 8) -> frames in [-1, 1]."""
        g = torch.Generator(device=z.device).manual_seed(seed) if seed is not None else None
        x = torch.randn((z.shape[0], 3, 64, 64), generator=g, device=z.device)
        ts = torch.linspace(self.cfg.train_steps - 1, 0, steps, device=z.device).round().long()
        for i, t in enumerate(ts):
            ab = self.abar[t]
            eps = self(x, t.repeat(len(x)), z)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i == len(ts) - 1:
                x = x0
            else:
                ab_next = self.abar[ts[i + 1]]
                x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        return x

    def save(self, path, **extra) -> None:
        cfg = asdict(self.cfg)
        cfg["widths"] = list(cfg["widths"])
        torch.save({"cfg": cfg, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "DiffusionDecoder":
        from modo_sim.checkpoints import safe_load

        ck = safe_load(path, map_location=device)
        cfg = ck["cfg"]
        cfg["widths"] = tuple(cfg["widths"])
        m = cls(DiffusionDecoderConfig(**cfg))
        m.load_state_dict(ck["state_dict"])
        return m.to(device).eval()
