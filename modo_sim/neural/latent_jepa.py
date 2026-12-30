# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] A small latent JEPA-style world model on 64x64 renders, trainable on a CPU (issue #475).

Published latent world models for manipulation (DINO-WM, V-JEPA 2-AC and others) use large pretrained encoders and
need a GPU. This one keeps their main idea at a size anyone can train: predict the *embedding* of future frames,
not their pixels.

* **Encoder**: a small CNN maps a 64x64 frame (the 128x128 render, averaged 2x2) to a latent vector ``z``.
* **Target encoder**: an exponential moving average (EMA) of the encoder, never trained by gradients. Its
  embeddings of future frames are the prediction targets (stop-gradient), as in BYOL and I-JEPA.
* **Predictor**: an MLP that maps ``(z, action)`` to the next latent (a residual update). Training rolls it out for
  ``rollout`` steps from one encoded frame and compares every predicted latent with the target embedding of the true
  frame (mean squared error), so it learns multi-step prediction.
* **Collapse guard**: a VICReg-style variance term keeps every latent dimension's spread above 1 within a batch.
* **Probe**: a linear read-out from latents to the 6-D pose the benchmark scores (pusher x, y, block x, y,
  cos and sin of the yaw), trained on the online encoder's latents with the encoder frozen to it (stop-gradient),
  so the latent space is learned without pose labels. Rollouts are decoded to poses with this probe.

Limits versus published models: no pretrained encoder, a few hundred thousand parameters, 64x64 input, and a
linear probe trained on the same simulator's poses. It is a teaching and research baseline, not a reproduction.

    python training/train_latent_jepa.py --data data/pusht_random --out runs/latent_jepa --steps 20000
    MODO_LATENT_JEPA_CKPT=runs/latent_jepa/latent_jepa.pt \\
        modo-eval --world-model modo_sim.neural.latent_jepa:LatentJEPAWorldModel --track quick

Training is resumable: ``<out>/train_state.pt`` every ``save_every`` steps; the same command continues from it.
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_checkpoint, load_resume_state, save_checkpoint

CKPT_ENV = "MODO_LATENT_JEPA_CKPT"


@dataclass
class JEPAConfig:
    latent: int = 64
    width: int = 32
    hidden: int = 256
    rollout: int = 4
    ema: float = 0.99
    var_weight: float = 1.0
    probe_weight: float = 1.0
    context: int = 2


def downsample(frames) -> np.ndarray:
    """uint8 (..., 128, 128, 3) -> float32 (..., 3, 64, 64) in [-1, 1], 2x2 average."""
    x = np.asarray(frames, dtype=np.float32)
    if x.shape[-3:-1] != (64, 64):
        h, w = x.shape[-3] // 2, x.shape[-2] // 2
        x = x[..., : 2 * h, : 2 * w, :].reshape(*x.shape[:-3], h, 2, w, 2, 3).mean((-4, -2))
    return np.moveaxis(x / 127.5 - 1.0, -1, -3).astype(np.float32)


def poses_from_states(S: np.ndarray) -> np.ndarray:
    """11-D states -> (pusher x, y, block x, y, cos yaw, sin yaw)."""
    S = np.asarray(S, np.float32)
    return np.concatenate([S[..., 0:2], S[..., 4:8]], -1)


def build(cfg: JEPAConfig):
    import torch
    from torch import nn

    w = cfg.width

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, w, 4, 2, 1), nn.GELU(),            # 32
                nn.Conv2d(w, 2 * w, 4, 2, 1), nn.GELU(),        # 16
                nn.Conv2d(2 * w, 2 * w, 4, 2, 1), nn.GELU(),    # 8
                nn.Conv2d(2 * w, 2 * w, 4, 2, 1), nn.GELU(),    # 4
                nn.Flatten(), nn.Linear(2 * w * 16, cfg.latent))

        def forward(self, x):
            return self.net(x)

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(cfg.latent + 2, cfg.hidden), nn.GELU(),
                                     nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.latent))

        def forward(self, z, a):
            return z + self.net(torch.cat([z, a], -1))

    class JEPA(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.encoder = Encoder()
            self.target = copy.deepcopy(self.encoder)
            for p in self.target.parameters():
                p.requires_grad_(False)
            self.predictor = Predictor()
            self.probe = nn.Linear(cfg.latent, 6)

        @torch.no_grad()
        def update_target(self):
            for p, q in zip(self.encoder.parameters(), self.target.parameters()):
                q.mul_(cfg.ema).add_(p.detach(), alpha=1 - cfg.ema)

    return JEPA()


def loss_fn(model, frames, actions, poses):
    """frames (B, R+1, 3, 64, 64), actions (B, R, 2), poses (B, R+1, 6) -> (total loss, parts)."""
    import torch

    cfg = model.cfg
    B, R1 = frames.shape[:2]
    z = model.encoder(frames[:, 0])
    with torch.no_grad():
        tgt = model.target(frames[:, 1:].reshape(B * (R1 - 1), *frames.shape[2:])).reshape(B, R1 - 1, -1)
    pred_loss = torch.zeros(())
    for k in range(R1 - 1):
        z = model.predictor(z, actions[:, k])
        pred_loss = pred_loss + ((z - tgt[:, k]) ** 2).mean()
    pred_loss = pred_loss / (R1 - 1)
    zo = model.encoder(frames.reshape(B * R1, *frames.shape[2:]))
    std = torch.sqrt(zo.var(0) + 1e-4)
    var_loss = torch.relu(1.0 - std).mean()
    probe_loss = ((model.probe(zo.detach()) - poses.reshape(B * R1, 6)) ** 2).mean()
    total = pred_loss + cfg.var_weight * var_loss + cfg.probe_weight * probe_loss
    return total, {"pred": float(pred_loss.detach()), "var": float(var_loss.detach()),
                   "probe": float(probe_loss.detach())}


def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[dict]:
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    out = []
    for p in paths:
        with np.load(p) as z:
            if "rgb" not in z.files:
                raise ValueError(f"{p} has no 'rgb' frames")
            out.append({"x": downsample(z["rgb"]), "action": z["action"].astype(np.float32),
                        "pose": poses_from_states(z["state"])})
    return out


def sample_batch(episodes: list[dict], rng: np.random.Generator, batch: int, rollout: int):
    ok = [e for e in episodes if len(e["x"]) > rollout]
    if not ok:
        raise ValueError(f"no episode has more than {rollout} frames")
    fr, ac, po = [], [], []
    for _ in range(batch):
        e = ok[int(rng.integers(len(ok)))]
        t = int(rng.integers(0, len(e["x"]) - rollout))
        fr.append(e["x"][t:t + rollout + 1])
        ac.append(e["action"][t:t + rollout])
        po.append(e["pose"][t:t + rollout + 1])
    return np.stack(fr), np.stack(ac), np.stack(po)


def train(data, out, steps: int = 20000, batch: int = 32, lr: float = 3e-4, save_every: int = 500, seed: int = 0,
          cfg: JEPAConfig | None = None, max_episodes: int | None = None, max_minutes: float | None = None,
          log=print) -> Path | None:
    """Train or resume on a CPU; return the final model path, or None when stopped by ``max_minutes``."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state_path, final = out / "train_state.pt", out / "latent_jepa.pt"
    cfg = cfg or JEPAConfig()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    step, st = 0, None
    if state_path.exists():
        st = load_resume_state(state_path, map_location="cpu")
        cfg = JEPAConfig(**st["cfg"])
    model = build(cfg)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed at step {step}")
    episodes = load_episodes(data, max_episodes)
    t0, hist = time.time(), []
    while step < steps:
        fr, ac, po = (torch.as_tensor(v) for v in sample_batch(episodes, rng, batch, cfg.rollout))
        loss, parts = loss_fn(model, fr, ac, po)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.update_target()
        hist.append(parts)
        step += 1
        if step % max(1, save_every) == 0 or step == steps:
            tmp = state_path.with_name(state_path.name + ".tmp")
            torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, state_path)
            m = {k: np.mean([h[k] for h in hist[-50:]]) for k in hist[-1]}
            log(f"step {step}/{steps} pred {m['pred']:.4f} var {m['var']:.3f} probe {m['probe']:.5f}")
            if max_minutes is not None and (time.time() - t0) / 60 > max_minutes and step < steps:
                log("time limit reached; rerun to continue")
                return None
    save_checkpoint({"cfg": asdict(cfg), "state_dict": model.state_dict(), "steps": step}, final)
    return final


class LatentJEPAWorldModel(WorldModelAPI):
    """World-model API adapter: encode the last context frame, roll the predictor, decode poses with the probe."""

    name = "latent_jepa"

    def __init__(self, model=None) -> None:
        if model is None:
            ckpt = os.environ.get(CKPT_ENV)
            if not ckpt:
                raise RuntimeError(f"set {CKPT_ENV} to a latent_jepa.pt from training/train_latent_jepa.py")
            st = load_checkpoint(ckpt)
            model = build(JEPAConfig(**st["cfg"]))
            model.load_state_dict(st["state_dict"])
        self.model = model.eval()
        self.context = int(model.cfg.context)

    def _probe(self, z) -> np.ndarray:
        p = self.model.probe(z).detach().cpu().numpy().astype(np.float64)
        n = np.hypot(p[..., 4], p[..., 5])
        n = np.where(n > 1e-6, n, 1.0)
        p[..., 4] /= n
        p[..., 5] /= n
        return p

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        import torch

        with torch.no_grad():
            z = self.model.encoder(torch.as_tensor(downsample(np.asarray(frames)[-self.context:])))
        self.z = z[-1:]
        return self._probe(z)

    def step(self, action: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            a = torch.as_tensor(np.clip(np.asarray(action, np.float32), -1, 1)).reshape(1, 2)
            self.z = self.model.predictor(self.z, a)
        return self._probe(self.z)[0]


__all__ = ["JEPAConfig", "LatentJEPAWorldModel", "build", "downsample", "train"]
