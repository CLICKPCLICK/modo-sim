# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A pixel-space world model: predicts the next 128x128 frame from the last frames and the action (issue #32).

Every other world model on the leaderboard imagines in a latent space and reads poses with a learned probe. This one
imagines frames, and the benchmark reads its poses from those frames with Modo's standard pose reader (the
``frames:`` world-model form, ``modo_sim.bench.world_model_api.FrameModel``), the same way for every image model.
Comparing it with World Model v0 trained on the same data shows whether frame prediction ranks policies better or
worse than a latent model.

Model: a small convolutional U-Net. Input: the last ``context`` frames (stacked channels, scaled to [-1, 1]); the
delta action enters every resolution through FiLM (a per-channel scale and shift). Output: the change from the last
frame (a residual), added to it and clipped. The output layer starts at zero, so before training the model predicts
"nothing moves", a frozen-world baseline, and it learns only what changes. Loss: L1 on pixels, with extra weight on
pixels that change, so the small moving pusher and block are not drowned by the static table.

Train (resumable: ``<out>/train_state.pt`` every ``--save-every`` steps; the final model is ``<out>/pixel_wm.pt``):

    python training/train_pixel_world_model.py --data data/pusht_random --out runs/pixel_wm --steps 30000

Score:

    MODO_PIXEL_WM_CKPT=runs/pixel_wm/pixel_wm.pt \\
        modo-eval --world-model frames:modo_sim.neural.pixel_world_model:PixelWorldModel --track mixed

Push-T only (the standard pose reader knows the Push-T scene).
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modo_sim.checkpoints import load_checkpoint, save_checkpoint, trusted_resume_load


@dataclass
class PixelConfig:
    context: int = 2       # frames given to the model (and to the benchmark's reset)
    width: int = 32        # channels at full resolution; x2 at every level down
    levels: int = 4        # 128 -> 64 -> 32 -> 16 -> 8
    change_weight: float = 10.0   # extra loss weight on pixels that change between frames


def build(cfg: PixelConfig):
    """The U-Net predictor as a torch module: frames (B, K, 3, H, W) in [-1, 1], actions (B, 2) -> next frame."""
    import torch
    from torch import nn

    class FiLM(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.lin = nn.Linear(2, 2 * ch)

        def forward(self, x, a):
            g, b = self.lin(a).chunk(2, -1)
            return x * (1 + g[..., None, None]) + b[..., None, None]

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(min(8, o), o), nn.SiLU(),
                             nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(min(8, o), o), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            chs = [cfg.width * 2 ** i for i in range(cfg.levels + 1)]
            self.inp = block(3 * cfg.context, chs[0])
            self.down = nn.ModuleList(block(chs[i], chs[i + 1]) for i in range(cfg.levels))
            self.film_d = nn.ModuleList(FiLM(chs[i + 1]) for i in range(cfg.levels))
            self.up = nn.ModuleList(block(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(cfg.levels)))
            self.film_u = nn.ModuleList(FiLM(chs[i]) for i in reversed(range(cfg.levels)))
            self.out = nn.Conv2d(chs[0], 3, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, frames, action):
            B, K = frames.shape[:2]
            x = self.inp(frames.reshape(B, K * 3, *frames.shape[-2:]))
            skips = [x]
            for blk, film in zip(self.down, self.film_d):
                x = film(blk(nn.functional.avg_pool2d(x, 2)), action)
                skips.append(x)
            skips.pop()
            for blk, film in zip(self.up, self.film_u):
                x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
                x = film(blk(torch.cat([x, skips.pop()], 1)), action)
            return torch.clamp(frames[:, -1] + self.out(x), -1.0, 1.0)

    return UNet()


def to_tensor(frames):
    """uint8 (..., H, W, 3) -> float (..., 3, H, W) in [-1, 1]."""
    import torch

    x = torch.as_tensor(np.asarray(frames), dtype=torch.float32)
    return x.movedim(-1, -3) / 127.5 - 1.0


def to_uint8(x) -> np.ndarray:
    """float (..., 3, H, W) in [-1, 1] -> uint8 (..., H, W, 3)."""
    return ((x.movedim(-3, -1).detach().cpu().numpy() + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)


def loss_fn(model, frames, actions, nxt):
    """Weighted L1 between the predicted and true next frames (uint8 batches in; scalar tensor out)."""
    import torch

    x, y = to_tensor(frames), to_tensor(nxt)
    dev = next(model.parameters()).device
    x, y, a = x.to(dev), y.to(dev), torch.as_tensor(actions, dtype=torch.float32, device=dev)
    pred = model(x, a)
    changed = ((y - x[:, -1]).abs().amax(1, keepdim=True) > 0.02).float()
    w = 1.0 + model.cfg.change_weight * changed
    return ((pred - y).abs() * w).mean()


def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[dict]:
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    out = []
    for p in paths:
        with np.load(p) as z:
            if "rgb" not in z.files:
                raise ValueError(f"{p} has no 'rgb' frames")
            out.append({"rgb": z["rgb"], "action": z["action"].astype(np.float32)})
    return out


def sample_batch(episodes: list[dict], rng: np.random.Generator, batch: int, context: int):
    """Context frames (B, K, H, W, 3), the action after the last context frame (B, 2) and the next frame."""
    ok = [e for e in episodes if len(e["rgb"]) > context]
    if not ok:
        raise ValueError(f"no episode has more than {context} frames")
    fr, ac, nx = [], [], []
    for _ in range(batch):
        e = ok[int(rng.integers(len(ok)))]
        t = int(rng.integers(context - 1, len(e["rgb"]) - 1))   # t: the last context frame
        fr.append(e["rgb"][t - context + 1:t + 1])
        ac.append(e["action"][t])
        nx.append(e["rgb"][t + 1])
    return np.stack(fr), np.stack(ac), np.stack(nx)


def train(data, out, steps: int = 30000, batch: int = 16, lr: float = 3e-4, save_every: int = 500, seed: int = 0,
          device: str = "cpu", cfg: PixelConfig | None = None, max_episodes: int | None = None,
          max_minutes: float | None = None, log=print) -> Path | None:
    """Train or resume; return the final model path, or None when stopped by ``max_minutes`` (rerun to continue).

    A stopped and resumed run matches one straight run: the data order comes from a saved generator.
    """
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state_path, final = out / "train_state.pt", out / "pixel_wm.pt"
    cfg = cfg or PixelConfig()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    step, st = 0, None
    if state_path.exists():
        st = trusted_resume_load(state_path, map_location=device)   # this run's own resume file
        cfg = PixelConfig(**st["cfg"])
    model = build(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed at step {step}")
    episodes = load_episodes(data, max_episodes)
    t0, losses = time.time(), []
    while step < steps:
        fr, ac, nx = sample_batch(episodes, rng, batch, cfg.context)
        loss = loss_fn(model, fr, ac, nx)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        step += 1
        if step % max(1, save_every) == 0 or step == steps:
            tmp = state_path.with_name(state_path.name + ".tmp")
            torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, state_path)
            log(f"step {step}/{steps} loss {np.mean(losses[-50:]):.4f}")
            if max_minutes is not None and (time.time() - t0) / 60 > max_minutes and step < steps:
                log("time limit reached; rerun to continue")
                return None
    save_checkpoint({"cfg": asdict(cfg), "state_dict": model.state_dict(), "steps": step}, final)
    return final


class PixelWorldModel:
    """Frame predictor for the ``frames:`` form: ``reset(frames, actions)`` and ``step(action) -> frame``.

    The checkpoint comes from ``MODO_PIXEL_WM_CKPT``; ``PixelWorldModel(model=...)`` takes a built module (tests).
    """

    name = "pixel_world_model"

    def __init__(self, model=None) -> None:
        if model is None:
            ckpt = os.environ.get("MODO_PIXEL_WM_CKPT")
            if not ckpt:
                raise RuntimeError("set MODO_PIXEL_WM_CKPT to a pixel_wm.pt from training/train_pixel_world_model.py")
            st = load_checkpoint(ckpt)
            model = build(PixelConfig(**st["cfg"]))
            model.load_state_dict(st["state_dict"])
        self.model = model.eval()
        self.context = int(model.cfg.context)

    def reset(self, frames, actions) -> None:
        self.frames = to_tensor(np.asarray(frames)[-self.context:])[None]   # (1, K, 3, H, W)

    def step(self, action) -> np.ndarray:
        import torch

        with torch.no_grad():
            a = torch.as_tensor(np.clip(np.asarray(action, np.float32), -1, 1)).reshape(1, 2)
            nxt = self.model(self.frames, a)
        self.frames = torch.cat([self.frames[:, 1:], nxt[:, None]], 1)
        return to_uint8(nxt[0])


__all__ = ["PixelConfig", "PixelWorldModel", "build", "train"]
