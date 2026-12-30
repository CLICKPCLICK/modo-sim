# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo World Model v0: a small action-conditioned latent world model (PyTorch).

Designed to train on free hardware (a Kaggle T4, or even a laptop CPU at reduced
scale) on the ``pusht_random`` dataset, and to be *measured* against MuJoCo, which
knows the exact physical state behind every frame.

Architecture (64x64 RGB frames):

* **Autoencoder** ``Encoder``/``Decoder``: 64x64x3 image <-> 16x8x8 latent.
* **State probe**: a small head that reads the physical state (pusher and T-block
  pose) out of a latent. It lets Modo score imagined rollouts with true physics
  quantities (pose error, coverage, success) instead of pixels alone, and lets
  state-based policies act *inside* the world model.
* **Dynamics**: a residual conv net that maps the last ``context`` latents and the
  action to the next latent, with FiLM action conditioning. Following the 2026
  Interactive World Simulator recipe, training adds Gaussian noise to the context
  latents so autoregressive rollouts stay stable, and unrolls several steps.

This is a deterministic baseline (v0); diffusion / consistency decoders are the
planned next step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# State layout produced by ModoPushT-v0 (see README):
# [pusher_x, pusher_y, pusher_vx, pusher_vy, t_x, t_y, cos_yaw, sin_yaw, t_vx, t_vy, t_wz]
POSE_IDX = [0, 1, 4, 5, 6, 7]  # what the probe predicts: pusher xy, T xy, cos/sin yaw
POSE_SCALE = np.array([0.3, 0.3, 0.3, 0.3, 1.0, 1.0], dtype=np.float32)
# Optional velocity head (issue #101): pusher vx, vy, T vx, vy and yaw rate, at these 11-D state indices.
VEL_IDX = [2, 3, 8, 9, 10]
VEL_SCALE = np.array([1.0, 1.0, 0.3, 0.3, 3.0], dtype=np.float32)

# Per task: which state entries the probe reads, their scale, the action size, and where in the
# probed pose the agent and the object position sit (for the evaluation errors).
TASKS = {
    "pusht": {"pose_idx": POSE_IDX, "pose_scale": POSE_SCALE.tolist(), "action_dim": 2,
              "agent": (0, 2), "object": (2, 4)},
    # ModoPickPlace-v0: hand xyz, finger opening, cube xyz, cube quaternion (wxyz)
    "pick_place": {"pose_idx": list(range(11)),
                   "pose_scale": [0.25, 0.25, 0.15, 0.04, 0.25, 0.25, 0.15, 1.0, 1.0, 1.0, 1.0],
                   "action_dim": 4, "agent": (0, 3), "object": (4, 7)},
}


@dataclass
class WorldModelConfig:
    image_size: int = 64
    latent_channels: int = 16
    width: int = 64
    context: int = 4
    action_dim: int = 2
    dyn_width: int = 128
    dyn_blocks: int = 4
    task: str = "pusht"
    # Off by default: no extra parameters, so existing checkpoints and training runs are unchanged.
    velocity_head: bool = False
    # Dynamics architecture: "conv" (FiLM residual convolutions, every existing checkpoint) or "transformer"
    # (attention over the latent grid's cells; see DynamicsTransformer). dyn_heads only matters for the transformer.
    dyn_arch: str = "conv"
    dyn_heads: int = 8

    @property
    def pose_idx(self) -> list[int]:
        return cast(list[int], TASKS[self.task]["pose_idx"])

    @property
    def pose_scale(self) -> np.ndarray:
        return np.asarray(TASKS[self.task]["pose_scale"], dtype=np.float32)


def preprocess_frames(rgb: np.ndarray, size: int = 64) -> np.ndarray:
    """uint8 (N, H, W, 3) -> uint8 (N, size, size, 3) by area averaging."""
    n, h, w, _ = rgb.shape
    f = h // size
    if f * size != h or w != h:
        raise ValueError(f"Expected square frames divisible by {size}, got {rgb.shape}")
    return rgb.reshape(n, size, f, size, f, 3).mean((2, 4)).round().astype(np.uint8)


def to_tensor(frames_u8: np.ndarray | torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(frames_u8)
    return x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    return x.clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
                                 nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        w = cfg.width
        self.net = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1), ResBlock(w),
            nn.Conv2d(w, w, 4, 2, 1), ResBlock(w),                # 32
            nn.Conv2d(w, 2 * w, 4, 2, 1), ResBlock(2 * w),        # 16
            nn.Conv2d(2 * w, 2 * w, 4, 2, 1), ResBlock(2 * w),    # 8
            nn.GroupNorm(8, 2 * w), nn.SiLU(), nn.Conv2d(2 * w, cfg.latent_channels, 1),
        )

    def forward(self, x):
        return torch.tanh(self.net(x))  # bounded latents keep rollouts in range


class Decoder(nn.Module):
    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        w = cfg.width
        self.net = nn.Sequential(
            nn.Conv2d(cfg.latent_channels, 2 * w, 3, padding=1), ResBlock(2 * w),
            nn.ConvTranspose2d(2 * w, 2 * w, 4, 2, 1), ResBlock(2 * w),   # 16
            nn.ConvTranspose2d(2 * w, w, 4, 2, 1), ResBlock(w),           # 32
            nn.ConvTranspose2d(w, w, 4, 2, 1), ResBlock(w),               # 64
            nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, 3, 3, padding=1),
        )

    def forward(self, z):
        return self.net(z)


class StateProbe(nn.Module):
    """Latent -> normalised physical pose (pusher xy, T xy, cos/sin yaw)."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        d = cfg.latent_channels * (cfg.image_size // 8) ** 2
        self.net = nn.Sequential(nn.Linear(d, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(),
                                 nn.Linear(256, len(cfg.pose_idx)))

    def forward(self, z):  # (..., C, H, W) -> (..., n_pose)
        return self.net(z.flatten(-3))


class VelocityProbe(nn.Module):
    """Latent -> normalised velocities (pusher vx, vy, T vx, vy, yaw rate); Push-T only."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        d = cfg.latent_channels * (cfg.image_size // 8) ** 2
        self.net = nn.Sequential(nn.Linear(d, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(),
                                 nn.Linear(256, len(VEL_IDX)))

    def forward(self, z):  # (..., C, H, W) -> (..., 5)
        return self.net(z.flatten(-3))


class FiLMRes(nn.Module):
    def __init__(self, c: int, cond: int) -> None:
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, padding=1)
        self.film = nn.Linear(cond, 2 * c)

    def forward(self, x, cond):
        s, b = self.film(cond)[:, :, None, None].chunk(2, 1)
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h) * (1 + s) + b
        return x + self.c2(F.silu(h))


class Dynamics(nn.Module):
    """(context latents, actions) -> next latent (residual on the last latent)."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        c = cfg.dyn_width
        cond = 128
        self.inp = nn.Conv2d(cfg.latent_channels * cfg.context, c, 3, padding=1)
        self.act = nn.Sequential(nn.Linear(cfg.action_dim * cfg.context, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.blocks = nn.ModuleList([FiLMRes(c, cond) for _ in range(cfg.dyn_blocks)])
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cfg.latent_channels, 3, padding=1))
        nn.init.zeros_(cast(nn.Conv2d, self.out[-1]).weight)
        nn.init.zeros_(cast(torch.Tensor, cast(nn.Conv2d, self.out[-1]).bias))

    def forward(self, z_ctx, a_ctx):
        # z_ctx: (B, K, C, H, W), a_ctx: (B, K, A) — the action taken after each context frame
        h = self.inp(z_ctx.flatten(1, 2))
        cond = self.act(a_ctx.flatten(1))
        for blk in self.blocks:
            h = blk(h, cond)
        return (z_ctx[:, -1] + self.out(h)).clamp(-1, 1)


class DynamicsTransformer(nn.Module):
    """(context latents, actions) -> next latent, with self-attention over the latent grid.

    Each of the H x W latent cells becomes one token: its C channels in all K context frames (K * C numbers),
    projected to ``dyn_width`` and given a learned position embedding. The K context actions are embedded and
    added to every token, and also enter as one extra token. ``dyn_blocks`` pre-norm transformer layers with
    ``dyn_heads`` heads mix the tokens; each cell token is read out as a change of the last latent at that cell
    (zero-initialised, so training starts from "nothing moves", as the convolutional dynamics does). Same inputs and
    outputs as ``Dynamics``.
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        d, c = cfg.dyn_width, cfg.latent_channels
        side = cfg.image_size // 8
        self.n_cells = side * side
        self.inp = nn.Linear(c * cfg.context, d)
        self.pos = nn.Parameter(torch.zeros(1, self.n_cells + 1, d))
        nn.init.normal_(self.pos, std=0.02)
        self.act = nn.Sequential(nn.Linear(cfg.action_dim * cfg.context, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, cfg.dyn_heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg.dyn_blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_ctx, a_ctx):
        # z_ctx: (B, K, C, H, W), a_ctx: (B, K, A)
        B, K, C, H, W = z_ctx.shape
        cells = z_ctx.permute(0, 3, 4, 1, 2).reshape(B, H * W, K * C)
        act = self.act(a_ctx.flatten(1))[:, None]                      # (B, 1, d)
        tok = torch.cat([self.inp(cells) + act, act], 1) + self.pos     # (B, H*W + 1, d)
        h = self.norm(self.blocks(tok))[:, : H * W]
        delta = self.out(h).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return (z_ctx[:, -1] + delta).clamp(-1, 1)


def make_dynamics(cfg: WorldModelConfig) -> nn.Module:
    if cfg.dyn_arch == "conv":
        return Dynamics(cfg)
    if cfg.dyn_arch == "transformer":
        if cfg.dyn_width % cfg.dyn_heads:
            raise ValueError(f"dyn_width {cfg.dyn_width} must be divisible by dyn_heads {cfg.dyn_heads}")
        return DynamicsTransformer(cfg)
    raise ValueError(f"unknown dyn_arch {cfg.dyn_arch!r}; use 'conv' or 'transformer'")


class ModoWorldModel(nn.Module):
    pose_scale: torch.Tensor
    vel_scale: torch.Tensor
    def __init__(self, cfg: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or WorldModelConfig()
        self.encoder, self.decoder = Encoder(self.cfg), Decoder(self.cfg)
        self.probe, self.dynamics = StateProbe(self.cfg), make_dynamics(self.cfg)
        self.register_buffer("pose_scale", torch.from_numpy(self.cfg.pose_scale))
        if self.cfg.velocity_head:
            if self.cfg.task != "pusht":
                raise ValueError("velocity_head is available for the pusht task only")
            self.vel_probe = VelocityProbe(self.cfg)
            self.register_buffer("vel_scale", torch.from_numpy(VEL_SCALE))

    # -- helpers -------------------------------------------------------------
    def pose_target(self, state: torch.Tensor) -> torch.Tensor:
        return state[..., self.cfg.pose_idx] / self.pose_scale

    def read_pose(self, z: torch.Tensor) -> torch.Tensor:
        """Physical pose (metres / unit vector) from latents: (..., n_pose)."""
        return self.probe(z) * self.pose_scale

    def velocity_target(self, state: torch.Tensor) -> torch.Tensor:
        return state[..., VEL_IDX] / self.vel_scale

    def read_velocity(self, z: torch.Tensor) -> torch.Tensor:
        """Velocities (m/s, rad/s) from latents: (..., 5); needs ``cfg.velocity_head``."""
        return self.vel_probe(z) * self.vel_scale

    @torch.no_grad()
    def rollout(self, z_ctx: torch.Tensor, a_ctx: torch.Tensor, future_actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive imagination.

        z_ctx (B, K, C, H, W) latents of the last K real frames; a_ctx (B, K-1, A) the
        actions between them; future_actions (B, T, A). Returns latents (B, T, C, H, W).
        """
        zs, acts, out = z_ctx, a_ctx, []
        for t in range(future_actions.shape[1]):
            acts_full = torch.cat([acts, future_actions[:, t:t + 1]], 1)[:, -self.cfg.context:]
            z_next = self.dynamics(zs[:, -self.cfg.context:], acts_full)
            out.append(z_next)
            zs = torch.cat([zs, z_next[:, None]], 1)[:, -self.cfg.context:]
            acts = acts_full[:, 1:]
        return torch.stack(out, 1)

    def save(self, path, **extra) -> None:
        cfg = asdict(self.cfg)
        if not cfg["velocity_head"]:
            del cfg["velocity_head"]   # checkpoints without the head stay loadable by older versions
        if cfg["dyn_arch"] == "conv":   # likewise: convolutional checkpoints keep their old config keys
            del cfg["dyn_arch"], cfg["dyn_heads"]
        torch.save({"cfg": cfg, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "ModoWorldModel":
        from modo_sim.checkpoints import safe_load

        ck = safe_load(path, map_location=device)
        m = cls(WorldModelConfig(**ck["cfg"]))
        m.load_state_dict(ck["state_dict"])
        return m.to(device).eval()


def pose_to_state(poses: np.ndarray, dt: float) -> np.ndarray:
    """Rebuild 11-D ModoPushT states from a sequence of probed poses (T, 6).

    Velocities are finite differences over ``dt`` (zero for the first frame).
    """
    poses = np.asarray(poses, dtype=np.float32)
    yaw = np.arctan2(poses[:, 5], poses[:, 4])
    vel = np.zeros((len(poses), 5), dtype=np.float32)
    if len(poses) > 1:
        vel[1:, 0:2] = np.diff(poses[:, 0:2], axis=0) / dt
        vel[1:, 2:4] = np.diff(poses[:, 2:4], axis=0) / dt
        vel[1:, 4] = np.angle(np.exp(1j * np.diff(yaw))) / dt
    unit = poses[:, 4:6] / np.linalg.norm(poses[:, 4:6], axis=1, keepdims=True).clip(1e-6)
    return np.concatenate([poses[:, 0:2], vel[:, 0:2], poses[:, 2:4], unit, vel[:, 2:5]], axis=1)
