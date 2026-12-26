# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""DINO-WM trained in-domain on Modo's own Push-T data: a frozen DINOv2 encoder, a learned predictor and a pose read-out.

The adapters in ``jepa_wms_modo.py`` score Meta's released DINO-WM / JEPA-WM checkpoints, which were trained on
pymunk Push-T, so they measure transfer. This module trains a DINO-WM-style model on Modo's random-play data and
scores it on Modo's benchmark, the in-domain comparison with Modo's World Model v0.

Model (the DINO-WM recipe, written here from the paper's description; no jepa-wms code is used or copied):

* **Encoder.** DINOv2 ViT-S/14 (``facebookresearch/dinov2``, Apache-2.0, loaded with ``torch.hub`` at run time),
  frozen. A 224 x 224 frame gives a 16 x 16 grid of 384-D patch features, average-pooled to ``grid x grid``
  tokens (default 8 x 8 = 64) to keep training cheap.
* **Predictor.** A transformer over the tokens of the last ``history`` frames (default 3), each frame's tokens
  conditioned on that step's action through a learned embedding, with a causal mask over frames. It predicts the
  next frame's tokens one Modo step (20 ms) ahead; imagination feeds its own predictions back.
* **Read-out.** A small MLP from the pooled tokens to Modo's 6-D pose (pusher x, y, block x, y in metres, yaw cosine
  and sine), trained on the encoded real frames together with the predictor.

Training (GPU; ``research/notebooks/runs/kaggle_dinowm_in_domain_gpu.ipynb``)::

    python benchmarks/external/dinowm_modo.py train --data data/pusht_random --out runs/dinowm_modo

Frames are encoded once and cached in ``<out>/features.pt``. Training state is saved every epoch in
``<out>/train_state.pt`` and resumed on restart; the final model is ``<out>/dinowm_modo.pt``. Scoring::

    export MODO_DINOWM_CKPT=runs/dinowm_modo/dinowm_modo.pt
    modo-eval --world-model benchmarks.external.dinowm_modo:DinoWMModo --track mixed --workers 1

Run from the repository root (``modo-eval`` imports ``package.module:Class`` from the working folder).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import trusted_resume_load

IMG = 224
FEAT_DIM = 384           # DINOv2 ViT-S/14
POSE_SCALE = np.array([0.3, 0.3, 0.3, 0.3, 1.0, 1.0], np.float32)


def pose_of(states: np.ndarray) -> np.ndarray:
    """11-D Modo states -> 6-D poses (pusher x, y, block x, y, cos, sin)."""
    s = np.asarray(states, np.float32)
    return s[..., [0, 1, 4, 5, 6, 7]]


def unit_yaw(pose: np.ndarray) -> np.ndarray:
    p = np.array(pose, np.float32, copy=True)
    n = np.linalg.norm(p[..., 4:6], axis=-1, keepdims=True)
    p[..., 4:6] = p[..., 4:6] / np.maximum(n, 1e-6)
    return p


def _nn():
    import torch
    from torch import nn
    return torch, nn


# DINOv2 hub code pinned to a commit, so the same Modo commit always runs the same outside code.
# MODO_DINOV2_REPO may point to a local checkout of facebookresearch/dinov2 (offline use); its commit is recorded.
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def dinov2_source() -> dict:
    """Where the DINOv2 code comes from: the pinned GitHub commit or a local checkout (for result provenance)."""
    local = os.environ.get("MODO_DINOV2_REPO")
    if local:
        import subprocess

        try:
            rev = subprocess.run(["git", "-C", local, "rev-parse", "HEAD"], capture_output=True, text=True,
                                 timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            rev = ""
        return {"repo": str(local), "commit": rev or "unknown", "source": "local"}
    return {"repo": "facebookresearch/dinov2", "commit": DINOV2_COMMIT, "source": "github"}


def build_encoder(kind: str = "dinov2_vits14", grid: int = 8):
    """Frozen frame encoder: uint8 frames (N, H, W, 3) -> tokens (N, grid*grid, FEAT_DIM)."""
    torch, nn = _nn()
    import torch.nn.functional as F

    class Encoder(nn.Module):
        def __init__(self, net, kind):
            super().__init__()
            self.net, self.kind, self.grid = net, kind, grid

        @torch.no_grad()
        def forward(self, frames):
            x = torch.as_tensor(np.asarray(frames), dtype=torch.float32, device=self._device()).permute(0, 3, 1, 2) / 255
            if self.kind == "standin":
                x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
                f = self.net(x)                                           # (N, FEAT_DIM, 32, 32)
            else:
                x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
                mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
                out = self.net.forward_features((x - mean) / std)["x_norm_patchtokens"]   # (N, 256, 384)
                side = int(out.shape[1] ** 0.5)
                f = out.transpose(1, 2).reshape(len(x), FEAT_DIM, side, side)
            f = F.adaptive_avg_pool2d(f, self.grid)
            return f.flatten(2).transpose(1, 2).contiguous()               # (N, grid*grid, FEAT_DIM)

        def _device(self):
            return next(self.net.parameters()).device

    if kind == "standin":   # tests: a fixed random conv instead of the downloaded DINOv2
        torch.manual_seed(0)
        net = nn.Conv2d(3, FEAT_DIM, 3, padding=1)
    else:
        src = dinov2_source()
        if src["source"] == "local":
            net = torch.hub.load(src["repo"], kind, source="local")
        else:
            net = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_COMMIT}", kind, trust_repo=True)
    net.eval().requires_grad_(False)
    return Encoder(net, kind)


def build_predictor(grid: int = 8, history: int = 3, dim: int = 256, depth: int = 4, heads: int = 8):
    torch, nn = _nn()

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            n = grid * grid
            self.n, self.history = n, history
            self.inp = nn.Linear(FEAT_DIM, dim)
            self.act = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.pos = nn.Parameter(torch.zeros(1, history * n, dim))
            layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, depth)
            self.out = nn.Linear(dim, FEAT_DIM)
            frame = torch.arange(history).repeat_interleave(n)
            self.register_buffer("mask", frame[None, :] > frame[:, None])     # True = blocked (causal over frames)

        def forward(self, tokens, actions):
            """tokens (B, history, n, F), actions (B, history, 2) -> next tokens of every frame (B, history, n, F)."""
            B, H = tokens.shape[:2]
            x = self.inp(tokens) + self.act(actions)[:, :, None]
            x = x.reshape(B, H * self.n, -1) + self.pos[:, : H * self.n]
            x = self.blocks(x, mask=self.mask[: H * self.n, : H * self.n])
            return tokens + self.out(x).reshape(B, H, self.n, FEAT_DIM)       # residual: predict the change

    return Predictor()


def build_readout(grid: int = 8):
    torch, nn = _nn()

    class Readout(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(grid * grid * FEAT_DIM // 16, 256), nn.SiLU(), nn.Linear(256, 6))
            self.reduce = nn.Linear(FEAT_DIM, FEAT_DIM // 16)

        def forward(self, tokens):  # (..., n, F) -> scaled pose (..., 6)
            return self.net(self.reduce(tokens).flatten(-2))

    return Readout()


class DinoWMModoBackend:
    """Encoder + predictor + read-out, loaded from a ``dinowm_modo.pt`` checkpoint."""

    def __init__(self, ckpt: str | Path, device: str | None = None, encoder=None) -> None:
        torch, _ = _nn()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st = torch.load(ckpt, map_location=self.device, weights_only=True)
        cfg = st["config"]
        self.grid, self.history = int(cfg["grid"]), int(cfg["history"])
        self.encoder = (encoder or build_encoder(cfg["encoder"], self.grid)).to(self.device)
        self.pred = build_predictor(self.grid, self.history, cfg["dim"], cfg["depth"]).to(self.device).eval()
        self.ro = build_readout(self.grid).to(self.device).eval()
        self.pred.load_state_dict(st["predictor"])
        self.ro.load_state_dict(st["readout"])
        self.scale = torch.as_tensor(POSE_SCALE, device=self.device)

    def encode(self, frames):
        return self.encoder(frames)

    def predict(self, tokens, actions):
        torch, _ = _nn()
        with torch.no_grad():
            return self.pred(tokens, actions)[:, -1]

    def readout(self, tokens):
        torch, _ = _nn()
        with torch.no_grad():
            return unit_yaw((self.ro(tokens) * self.scale).cpu().numpy())


class DinoWMModo(WorldModelAPI):
    """Modo benchmark adapter. The checkpoint comes from ``MODO_DINOWM_CKPT``."""

    name = "dinowm_modo"
    batched = True

    def __init__(self, backend=None) -> None:
        if backend is None:
            ckpt = os.environ.get("MODO_DINOWM_CKPT")
            if not ckpt:
                raise RuntimeError("set MODO_DINOWM_CKPT to a dinowm_modo.pt made by "
                                   "'python benchmarks/external/dinowm_modo.py train'")
            backend = DinoWMModoBackend(ckpt)
        self.b = backend
        self.context = self.b.history

    def reset_batch(self, frames, actions, states=None):
        torch, _ = _nn()
        F = np.asarray(frames)
        B, K = F.shape[:2]
        tok = self.b.encode(F.reshape(B * K, *F.shape[2:]))
        poses = self.b.readout(tok).reshape(B, K, 6)
        tok = tok.reshape(B, K, *tok.shape[1:])
        H = self.b.history
        if K < H:                                  # pad a short context by repeating its first frame
            tok = torch.cat([tok[:, :1].expand(B, H - K, *tok.shape[2:]), tok], 1)
        self.tokens = tok[:, -H:]
        A = np.zeros((B, H, 2), np.float32)        # the action after each context frame; the last slot is set at step
        a = np.asarray(actions, np.float32).reshape(B, -1, 2)[:, -(H - 1):] if H > 1 else np.zeros((B, 0, 2))
        A[:, H - 1 - a.shape[1]:H - 1] = a
        self.actions = torch.as_tensor(A, device=self.tokens.device)
        return poses

    def step_batch(self, actions):
        torch, _ = _nn()
        a = torch.as_tensor(np.asarray(actions, np.float32), device=self.tokens.device)
        self.actions[:, -1] = a
        nxt = self.b.predict(self.tokens, self.actions)
        self.tokens = torch.cat([self.tokens[:, 1:], nxt[:, None]], 1)
        self.actions = torch.cat([self.actions[:, 1:], torch.zeros_like(self.actions[:, :1])], 1)
        return self.b.readout(nxt)

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions)[None])[0]

    def step(self, action):
        return self.step_batch(np.asarray(action)[None])[0]


# ---------------------------------------------------------------------------------------------- training


def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[dict]:
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    out = []
    for p in paths:
        with np.load(p) as z:
            out.append({k: z[k] for k in ("rgb", "state", "action")})
    return out


def _save_atomic(obj, path: Path) -> None:
    torch, _ = _nn()
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def encode_episodes(episodes, encoder, out: Path, batch: int = 64) -> list:
    """Token tensors (T+1, n, F) per episode, cached in ``out/features.pt`` (float16)."""
    torch, _ = _nn()
    cache = out / "features.pt"
    if cache.exists():
        feats = torch.load(cache, weights_only=True)
        if len(feats) == len(episodes):
            return [f.float() for f in feats]
    feats = []
    for ep in episodes:
        rgb = ep["rgb"]
        feats.append(torch.cat([encoder(rgb[i:i + batch]).cpu() for i in range(0, len(rgb), batch)]).half())
    _save_atomic(feats, cache)
    return [f.float() for f in feats]


def train(data: str | Path, out: str | Path, epochs: int = 20, batch: int = 32, history: int = 3, grid: int = 8,
          dim: int = 256, depth: int = 4, lr: float = 3e-4, rollout: int = 2, max_episodes: int | None = None,
          encoder: str = "dinov2_vits14", device: str | None = None, seed: int = 0, steps_per_epoch: int = 500,
          log=print) -> Path:
    """Train predictor and read-out on Modo episodes; resumes from ``out/train_state.pt``. Returns the model path."""
    torch, _ = _nn()
    import torch.nn.functional as F

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    episodes = load_episodes(data, max_episodes)
    enc = build_encoder(encoder, grid).to(device)
    feats = encode_episodes(episodes, enc, out)
    poses = [torch.as_tensor(pose_of(ep["state"]) / POSE_SCALE) for ep in episodes]
    acts = [torch.as_tensor(ep["action"], dtype=torch.float32) for ep in episodes]
    pred = build_predictor(grid, history, dim, depth).to(device)
    ro = build_readout(grid).to(device)
    opt = torch.optim.AdamW(list(pred.parameters()) + list(ro.parameters()), lr=lr, weight_decay=1e-4)
    cfg = {"grid": grid, "history": history, "dim": dim, "depth": depth, "encoder": encoder,
           "encoder_source": None if encoder == "standin" else dinov2_source()}
    state_path, start, losses = out / "train_state.pt", 0, []
    if state_path.exists():
        st = trusted_resume_load(state_path, map_location=device)   # this run's own resume file
        pred.load_state_dict(st["predictor"])
        ro.load_state_dict(st["readout"])
        opt.load_state_dict(st["opt"])
        start, losses = int(st["epoch"]), list(st["losses"])
        rng = st["rng"]
        log(f"resumed at epoch {start}")
    need = history + rollout
    usable = [i for i, f in enumerate(feats) if len(f) >= need]
    if not usable:
        raise ValueError(f"episodes must have at least {need} frames")
    for epoch in range(start, epochs):
        pred.train()
        ro.train()
        total = 0.0
        for _ in range(steps_per_epoch):
            idx = rng.choice(usable, size=batch)
            ts = [int(rng.integers(0, len(feats[i]) - need + 1)) for i in idx]
            tok = torch.stack([feats[i][t:t + need] for i, t in zip(idx, ts)]).to(device)       # (B, need, n, F)
            act = torch.stack([acts[i][t:t + need - 1] for i, t in zip(idx, ts)]).to(device)   # (B, need-1, 2)
            pos = torch.stack([poses[i][t:t + need] for i, t in zip(idx, ts)]).to(device)
            ctx, a = tok[:, :history], act[:, :history]
            loss_pred = 0.0
            for k in range(rollout):            # teacher-forced first step, then the model's own predictions
                nxt = pred(ctx, a)
                loss_pred = loss_pred + F.mse_loss(nxt, tok[:, k + 1:k + 1 + history])
                ctx = torch.cat([ctx[:, 1:], nxt[:, -1:]], 1)
                a = act[:, k + 1:k + 1 + history] if k + 1 + history <= act.shape[1] else torch.cat(
                    [act[:, k + 1:], torch.zeros_like(act[:, :1])], 1)
            loss_ro = F.mse_loss(ro(tok), pos)
            loss = loss_pred / rollout + loss_ro
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        losses.append(total / steps_per_epoch)
        log(f"epoch {epoch + 1}/{epochs} loss {losses[-1]:.5f}")
        _save_atomic({"predictor": pred.state_dict(), "readout": ro.state_dict(), "opt": opt.state_dict(),
                      "epoch": epoch + 1, "losses": losses, "rng": rng, "config": cfg}, state_path)
    final = out / "dinowm_modo.pt"
    _save_atomic({"predictor": pred.state_dict(), "readout": ro.state_dict(), "config": cfg, "losses": losses}, final)
    return final


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train predictor and read-out on Modo episodes (resumable)")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--steps-per-epoch", type=int, default=500)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--max-episodes", type=int, default=None)
    t.add_argument("--encoder", default="dinov2_vits14")
    a = p.parse_args(argv)
    path = train(a.data, a.out, epochs=a.epochs, batch=a.batch, max_episodes=a.max_episodes, encoder=a.encoder,
                 steps_per_epoch=a.steps_per_epoch)
    print(f"model: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
