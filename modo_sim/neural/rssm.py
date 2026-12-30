# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A small recurrent state-space model (Dreamer-style RSSM) on images, as a baseline world model.

The latent state has a deterministic part ``h`` (a GRU) and a stochastic part ``z`` (a diagonal Gaussian):

    h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])
    prior     p(z_t | h_t)          (used for imagination)
    posterior q(z_t | h_t, e_t)     (e_t: the encoded 64x64 frame)

A convolutional decoder reconstructs the frame from ``[h_t, z_t]`` and a small head reads the pose (pusher x, y,
block x, y, cos yaw, sin yaw) from it. Training uses frame MSE + pose MSE + the KL between posterior and prior
(KL balancing and free nats as in DreamerV2). The default size trains on one free T4 in a few hours.

``RSSMWorldModel`` is the ``WorldModelAPI`` adapter (``MODO_RSSM_CKPT``): it filters the context frames with the
posterior means and imagines with the prior means, so a rollout is deterministic. Episodes of a batch run through
the same network calls, batched.

    python training/train_rssm.py --data datasets/pusht_random --out runs/rssm
    MODO_RSSM_CKPT=runs/rssm/last.pt modo-eval --world-model modo_sim.neural.rssm:RSSMWorldModel
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_checkpoint, trusted_resume_load

POSE_IDX = [0, 1, 4, 5, 6, 7]


@dataclass
class RSSMConfig:
    depth: int = 32          # conv channels of the first layer (x1, x2, x4, x8)
    deter: int = 200         # GRU size
    stoch: int = 30          # Gaussian latent size
    hidden: int = 200        # MLP width
    image_size: int = 64
    context: int = 2         # real frames the adapter filters before imagining
    free_nats: float = 1.0
    kl_balance: float = 0.8
    kl_scale: float = 1.0
    pose_scale: float = 10.0


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_rssm(cfg: RSSMConfig):
    torch, nn = _torch()
    F = nn.functional
    d, D, S, H = cfg.depth, cfg.deter, cfg.stoch, cfg.hidden
    if cfg.image_size != 64:
        raise ValueError("the RSSM's encoder and decoder are built for 64x64 frames")
    emb = 8 * d * 16

    class RSSM(nn.Module):  # type: ignore[name-defined]  # torch is imported lazily
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.enc = nn.Sequential(
                nn.Conv2d(3, d, 4, 2, 1), nn.ELU(), nn.Conv2d(d, 2 * d, 4, 2, 1), nn.ELU(),
                nn.Conv2d(2 * d, 4 * d, 4, 2, 1), nn.ELU(), nn.Conv2d(4 * d, 8 * d, 4, 2, 1), nn.ELU(), nn.Flatten())
            self.img_in = nn.Sequential(nn.Linear(S + 2, H), nn.ELU())
            self.gru = nn.GRUCell(H, D)
            self.prior_net = nn.Sequential(nn.Linear(D, H), nn.ELU(), nn.Linear(H, 2 * S))
            self.post_net = nn.Sequential(nn.Linear(D + emb, H), nn.ELU(), nn.Linear(H, 2 * S))
            self.dec_in = nn.Linear(D + S, emb)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(8 * d, 4 * d, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(4 * d, 2 * d, 4, 2, 1),
                nn.ELU(), nn.ConvTranspose2d(2 * d, d, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(d, 3, 4, 2, 1))
            self.pose_head = nn.Sequential(nn.Linear(D + S, H), nn.ELU(), nn.Linear(H, H), nn.ELU(), nn.Linear(H, 6))
            self.register_buffer("pos_mu", torch.zeros(4))
            self.register_buffer("pos_sd", torch.ones(4))

        @staticmethod
        def _gauss(x):
            mean, std = x.chunk(2, -1)
            return mean, F.softplus(std) + 0.1

        def initial(self, B: int, device=None):
            return torch.zeros(B, D, device=device), torch.zeros(B, S, device=device)

        def img_step(self, h, z, a):
            h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
            return (h, *self._gauss(self.prior_net(h)))

        def encode(self, frames):
            """frames (B, T, 3, 64, 64) in [-1, 1] -> embeddings (B, T, E)."""
            B, T = frames.shape[:2]
            return self.enc(frames.flatten(0, 1)).view(B, T, -1)

        def observe(self, frames, actions, sample: bool = True):
            """Filter a sequence. actions (B, T-1, 2): the action after each frame but the last.

            Returns features (B, T, D+S) and the prior and posterior (mean, std), each (B, T, S).
            """
            B, T = frames.shape[:2]
            e = self.encode(frames)
            h, z = self.initial(B, frames.device)
            feats, pm, ps, qm, qs = [], [], [], [], []
            for t in range(T):
                a = actions[:, t - 1] if t > 0 else torch.zeros(B, 2, device=frames.device)
                h, m0, s0 = self.img_step(h, z, a)
                m1, s1 = self._gauss(self.post_net(torch.cat([h, e[:, t]], -1)))
                z = m1 + s1 * torch.randn_like(s1) if sample else m1
                feats.append(torch.cat([h, z], -1))
                pm.append(m0)
                ps.append(s0)
                qm.append(m1)
                qs.append(s1)
            st = lambda xs: torch.stack(xs, 1)  # noqa: E731
            return st(feats), (st(pm), st(ps)), (st(qm), st(qs))

        def decode(self, feat):
            lead = feat.shape[:-1]
            x = self.dec(self.dec_in(feat.reshape(-1, feat.shape[-1])).view(-1, 8 * d, 4, 4))
            return x.view(*lead, 3, 64, 64)

        def pose(self, feat):
            """Features -> pose (..., 6) in metres with a unit (cos, sin)."""
            out = self.pose_head(feat)
            pos = out[..., :4] * self.pos_sd + self.pos_mu
            cs = out[..., 4:]
            return torch.cat([pos, cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)], -1)

    return RSSM()


def kl_loss(prior, post, cfg: RSSMConfig):
    """Balanced KL(post || prior) with free nats, summed over latent dims, averaged over batch and time."""
    torch, _ = _torch()

    def kl(qm, qs, pm, ps):
        return (torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)

    (pm, ps), (qm, qs) = prior, post
    lhs = kl(qm.detach(), qs.detach(), pm, ps).mean()
    rhs = kl(qm, qs, pm.detach(), ps.detach()).mean()
    fn = cfg.free_nats
    return cfg.kl_balance * lhs.clamp_min(fn) + (1 - cfg.kl_balance) * rhs.clamp_min(fn)


def load_episodes(data: str | Path, max_episodes: int | None = None, size: int = 64) -> dict:
    """Frames (N, size, size, 3) uint8, poses (N, 6), actions (N, 2) (zero after each episode's last frame), starts."""
    from modo_sim.neural.world_model import preprocess_frames

    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    frames, poses, actions, starts = [], [], [], [0]
    for p in paths:
        with np.load(p) as z:
            rgb, s, a = z["rgb"], z["state"].astype(np.float32), z["action"].astype(np.float32)
        frames.append(preprocess_frames(rgb, size))
        poses.append(s[:, POSE_IDX])
        act = np.zeros((len(s), 2), np.float32)
        act[:len(a)] = a[:len(s)]
        actions.append(act)
        starts.append(starts[-1] + len(s))
    return {"frames": np.concatenate(frames), "poses": np.concatenate(poses), "actions": np.concatenate(actions),
            "starts": np.array(starts)}


def window_starts(starts: np.ndarray, length: int) -> np.ndarray:
    """Start indices of all windows of ``length`` frames that stay inside one episode."""
    out = [np.arange(a, b - length + 1) for a, b in zip(starts[:-1], starts[1:]) if b - a >= length]
    if not out:
        raise ValueError(f"no episode has {length} frames")
    return np.concatenate(out)


def train(data, out, cfg: RSSMConfig | None = None, steps: int = 20000, batch: int = 16, length: int = 32,
          lr: float = 3e-4, max_episodes: int | None = None, seed: int = 0, device: str | None = None,
          save_every: int = 500, log=print) -> dict:
    """Train an RSSM and save ``out/last.pt`` every ``save_every`` steps; a later call resumes from it.

    Returns the losses of this call. ``out/last.pt`` holds everything the adapter needs.
    """
    torch, _ = _torch()
    from modo_sim.neural.world_model import to_tensor

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "last.pt"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = load_episodes(data, max_episodes)
    if ck.exists():
        st = trusted_resume_load(ck)   # this run's own resume file
        cfg = RSSMConfig(**st["config"])
    cfg = cfg or RSSMConfig()
    torch.manual_seed(seed)
    model = build_rssm(cfg).to(device)
    pos = d["poses"][:, :4]
    model.pos_mu.copy_(torch.as_tensor(pos.mean(0)))
    model.pos_sd.copy_(torch.as_tensor(pos.std(0) + 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    rng = np.random.default_rng(seed)
    step = 0
    if ck.exists():
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed at step {step}")
    wins = window_starts(d["starts"], length)
    frames = torch.from_numpy(d["frames"])
    poses = torch.from_numpy(d["poses"])
    acts = torch.from_numpy(d["actions"])
    offs = torch.arange(length)

    def save():
        tmp = ck.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
                    "step": step, "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(ck)

    losses, t0 = [], time.time()
    model.train()
    while step < steps:
        idx = torch.as_tensor(rng.choice(wins, batch))[:, None] + offs               # (B, L)
        x = to_tensor(frames[idx].flatten(0, 1)).view(batch, length, 3, 64, 64).to(device)
        a = acts[idx][:, :-1].to(device)
        p = poses[idx].to(device)
        feat, prior, post = model.observe(x, a, sample=True)
        rec = ((model.decode(feat) - x) ** 2).sum((2, 3, 4)).mean() / (64 * 64)
        out_p = model.pose_head(feat)
        pose_l = (((out_p[..., :4] - (p[..., :4] - model.pos_mu) / model.pos_sd) ** 2).mean()
                  + ((out_p[..., 4:] - p[..., 4:]) ** 2).mean())
        kl = kl_loss(prior, post, cfg)
        loss = rec + cfg.pose_scale * pose_l + cfg.kl_scale * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        step += 1
        losses.append({"loss": float(loss), "rec": float(rec), "pose": float(pose_l), "kl": float(kl)})
        if step % save_every == 0 or step == steps:
            save()
            m = {k: float(np.mean([x[k] for x in losses[-50:]])) for k in losses[-1]}
            log(f"step {step}/{steps} " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
                + f" ({time.time() - t0:.0f} s)")
    if not ck.exists():
        save()
    return {"losses": losses, "step": step}


class RSSMWorldModel(WorldModelAPI):
    """The RSSM as a benchmark world model: posterior means over the context frames, prior means after that."""

    name = "rssm"
    context = 2

    def __init__(self, ckpt: str | Path | None = None) -> None:
        torch, _ = _torch()
        ckpt = ckpt or os.environ.get("MODO_RSSM_CKPT")
        if not ckpt:
            raise RuntimeError("set MODO_RSSM_CKPT to a checkpoint made by training/train_rssm.py")
        st = load_checkpoint(ckpt)   # weights_only=True; refuses files that need full unpickling
        self.cfg = RSSMConfig(**st["config"])
        self.model = build_rssm(self.cfg)
        self.model.load_state_dict(st["state_dict"])
        self.model.eval()
        self.context = int(self.cfg.context)

    def reset_batch(self, frames, actions, states=None):
        torch, _ = _torch()
        from modo_sim.neural.world_model import preprocess_frames, to_tensor

        frames = np.asarray(frames, np.uint8)
        B, K = frames.shape[:2]
        x = to_tensor(preprocess_frames(frames.reshape(B * K, *frames.shape[2:]), 64)).view(B, K, 3, 64, 64)
        a = torch.as_tensor(np.clip(np.asarray(actions, np.float32).reshape(B, K - 1, 2), -1, 1))
        with torch.no_grad():
            feat, _, _ = self.model.observe(x, a, sample=False)
            poses = self.model.pose(feat)
        S = self.cfg.stoch
        self.h, self.z = feat[:, -1, :-S].clone(), feat[:, -1, -S:].clone()
        return poses.numpy().astype(np.float32)

    def step_batch(self, actions):
        torch, _ = _torch()
        a = torch.as_tensor(np.clip(np.asarray(actions, np.float32).reshape(-1, 2), -1, 1))
        with torch.no_grad():
            self.h, self.z, _ = self.model.img_step(self.h, self.z, a)
            return self.model.pose(torch.cat([self.h, self.z], -1)).numpy().astype(np.float32)

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions, np.float32).reshape(1, -1, 2))[0]

    def step(self, action):
        return self.step_batch(np.asarray(action, np.float32).reshape(1, 2))[0]


__all__ = ["RSSMConfig", "RSSMWorldModel", "build_rssm", "kl_loss", "load_episodes", "train", "window_starts"]
