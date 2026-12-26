# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A DreamerV3-style world model trained on Modo's Push-T images, scored on the Fidelity Benchmark (issue #257).

A clean re-implementation of the world-model part of DreamerV3 (Hafner et al., "Mastering Diverse Domains through
World Models", 2023, arXiv:2301.04104) from the paper; no code is copied. The reference implementation
(github.com/danijar/dreamerv3) is MIT-licensed. What is kept from the paper:

* an RSSM with a GRU deterministic path and **discrete stochastic latents** (groups of one-hot categoricals),
  sampled with straight-through gradients and **1% unimix** in the categorical probabilities;
* **KL balancing with free bits**: dynamics loss KL(sg(post) || prior) x 0.5 and representation loss
  KL(post || sg(prior)) x 0.1, each clipped below at 1 nat;
* a conv encoder and decoder with LayerNorm-style normalisation and SiLU;
* **symlog** squared error for vector targets (here the pose read-out).

The actor and critic of DreamerV3 are not needed: the benchmark only rolls the world model forward. A pose head
(pusher x, y, block x, y, cos and sin of yaw) is trained jointly, which is how Modo's own World Model v0 reports
poses. Imagination uses the mode of each categorical, so a rollout is deterministic.

Train (resumable: ``out/last.pt`` is written every ``--save-every`` steps and a rerun continues from it):

    python benchmarks/external/dreamerv3_modo.py --data data/pusht_random --out runs/dreamerv3 --steps 30000

Score (from the repository root):

    MODO_DREAMERV3_CKPT=runs/dreamerv3/last.pt \\
        modo-eval --world-model benchmarks.external.dreamerv3_modo:DreamerV3WM --track mixed

Coordination with #119: the Gaussian-latent RSSM baseline (``modo_sim/neural/rssm.py``, PR #241) and this module
differ in the latent (Gaussian vs categorical), the KL scheme and the losses, which are what make a model
DreamerV3-style. The data loading and window sampling here follow the same ``chunk_*/episode_*.npz`` format.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI


@dataclass
class Config:
    img: int = 64            # frames are resized to img x img
    depth: int = 32          # encoder channels: depth, 2 depth, 4 depth, 8 depth
    deter: int = 512         # GRU state
    groups: int = 32         # categorical latents
    classes: int = 32        # classes per latent
    hidden: int = 512
    unimix: float = 0.01
    free_nats: float = 1.0
    kl_dyn: float = 0.5
    kl_rep: float = 0.1
    pose_scale: float = 1.0
    context: int = 2         # real frames given to the benchmark adapter


def symlog(x):
    import torch

    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    import torch

    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def build(cfg: Config):
    """The DreamerV3-style world model (encoder, RSSM, decoder, pose head) as one torch module."""
    import torch
    from torch import nn

    def norm(c):
        return nn.GroupNorm(1, c)   # LayerNorm over channels and pixels

    class WM(nn.Module):
        def __init__(self):
            super().__init__()
            d, s = cfg.depth, cfg.img // 16
            self.cfg = cfg
            self.enc = nn.Sequential(
                nn.Conv2d(3, d, 4, 2, 1), norm(d), nn.SiLU(),
                nn.Conv2d(d, 2 * d, 4, 2, 1), norm(2 * d), nn.SiLU(),
                nn.Conv2d(2 * d, 4 * d, 4, 2, 1), norm(4 * d), nn.SiLU(),
                nn.Conv2d(4 * d, 8 * d, 4, 2, 1), norm(8 * d), nn.SiLU(), nn.Flatten())
            embed = 8 * d * s * s
            stoch = cfg.groups * cfg.classes
            feat = cfg.deter + stoch
            self.img_in = nn.Sequential(nn.Linear(stoch + 2, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU())
            self.gru = nn.GRUCell(cfg.hidden, cfg.deter)
            self.prior = nn.Sequential(nn.Linear(cfg.deter, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
                                       nn.Linear(cfg.hidden, stoch))
            self.post = nn.Sequential(nn.Linear(cfg.deter + embed, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
                                      nn.Linear(cfg.hidden, stoch))
            self.dec_in = nn.Linear(feat, 8 * d * s * s)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(8 * d, 4 * d, 4, 2, 1), norm(4 * d), nn.SiLU(),
                nn.ConvTranspose2d(4 * d, 2 * d, 4, 2, 1), norm(2 * d), nn.SiLU(),
                nn.ConvTranspose2d(2 * d, d, 4, 2, 1), norm(d), nn.SiLU(),
                nn.ConvTranspose2d(d, 3, 4, 2, 1))
            self.pose = nn.Sequential(nn.Linear(feat, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
                                      nn.Linear(cfg.hidden, 6))

        # --- categorical latents -------------------------------------------------------------------------------
        def probs(self, logits):
            p = torch.softmax(logits.view(*logits.shape[:-1], cfg.groups, cfg.classes), -1)
            return p * (1 - cfg.unimix) + cfg.unimix / cfg.classes

        def sample(self, logits, mode: bool):
            p = self.probs(logits)
            if mode:
                idx = p.argmax(-1)
            else:
                idx = torch.distributions.Categorical(probs=p).sample()
            one = nn.functional.one_hot(idx, cfg.classes).to(p.dtype)
            if not mode:
                one = one + p - p.detach()   # straight-through
            return one.flatten(-2)

        def kl(self, post_logits, prior_logits):
            """Per-sample KL(post || prior) summed over the latent groups."""
            p, q = self.probs(post_logits), self.probs(prior_logits)
            return (p * (p.log() - q.log())).sum((-1, -2))

        # --- one step ------------------------------------------------------------------------------------------
        def img_step(self, h, z, a):
            h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
            return h, self.prior(h)

        def obs_logits(self, h, embed):
            return self.post(torch.cat([h, embed], -1))

        def read_pose(self, h, z):
            return symexp(self.pose(torch.cat([h, z], -1)))

        def decode(self, h, z):
            d, s = cfg.depth, cfg.img // 16
            return self.dec(self.dec_in(torch.cat([h, z], -1)).view(-1, 8 * d, s, s))

        def initial(self, b, device):
            return (torch.zeros(b, cfg.deter, device=device), torch.zeros(b, cfg.groups * cfg.classes, device=device))

    return WM()


def preprocess(frames, img: int):
    """uint8 frames (..., H, W, 3) -> float tensor (..., 3, img, img) in [-0.5, 0.5]."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(frames), dtype=torch.float32)
    lead = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2) / 255.0 - 0.5
    if x.shape[-1] != img:
        x = F.interpolate(x, size=(img, img), mode="bilinear", align_corners=False, antialias=True)
    return x.reshape(*lead, 3, img, img)


def unit_yaw(p: np.ndarray) -> np.ndarray:
    """Poses with the (cos, sin) part scaled to unit length."""
    p = np.array(p, dtype=np.float32)
    n = np.linalg.norm(p[..., 4:6], axis=-1, keepdims=True)
    p[..., 4:6] = np.where(n > 1e-6, p[..., 4:6] / np.maximum(n, 1e-6), np.array([1.0, 0.0], np.float32))
    return p


# --- training ------------------------------------------------------------------------------------------------------

def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[dict]:
    """Modo episodes with frames: ``chunk_*/episode_*.npz`` holding ``rgb``, ``state`` and ``action``."""
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    out = []
    for p in paths:
        with np.load(p) as z:
            if "rgb" not in z.files:
                raise ValueError(f"{p} has no 'rgb' frames; generate the data with frames (obs_mode rgb_state)")
            out.append({"rgb": z["rgb"], "state": z["state"].astype(np.float32),
                        "action": z["action"].astype(np.float32)})
    return out


def sample_batch(episodes: list[dict], rng: np.random.Generator, batch: int, length: int):
    """``batch`` windows of ``length`` frames inside single episodes: frames (B, L, H, W, 3), actions (B, L, 2)
    (action t leads from frame t to frame t+1; the last one is unused) and poses (B, L, 6)."""
    ok = [i for i, e in enumerate(episodes) if len(e["rgb"]) >= length]
    if not ok:
        raise ValueError(f"no episode has {length} frames")
    fr, ac, po = [], [], []
    for _ in range(batch):
        e = episodes[ok[rng.integers(len(ok))]]
        t = int(rng.integers(0, len(e["rgb"]) - length + 1))
        fr.append(e["rgb"][t:t + length])
        a = np.zeros((length, 2), np.float32)
        n = min(length, len(e["action"]) - t)
        a[:n] = e["action"][t:t + n]
        ac.append(a)
        po.append(e["state"][t:t + length][:, POSE_IDX])
    return np.stack(fr), np.stack(ac), np.stack(po)


def loss_fn(model, frames, actions, poses):
    """DreamerV3 world-model loss on a batch of windows; returns (total, parts)."""
    import torch

    cfg = model.cfg
    B, L = frames.shape[:2]
    x = preprocess(frames, cfg.img).to(next(model.parameters()).device)
    a = torch.as_tensor(actions, device=x.device)
    y = torch.as_tensor(poses, device=x.device)
    embed = model.enc(x.flatten(0, 1)).view(B, L, -1)
    h, z = model.initial(B, x.device)
    a_prev = torch.zeros(B, 2, device=x.device)
    recon, pose_l, dyn, rep = 0.0, 0.0, 0.0, 0.0
    for t in range(L):
        h, prior = model.img_step(h, z, a_prev)
        post = model.obs_logits(h, embed[:, t])
        z = model.sample(post, mode=False)
        recon = recon + ((model.decode(h, z) - x[:, t]) ** 2).sum((1, 2, 3)).mean()
        pose_l = pose_l + ((model.pose(torch.cat([h, z], -1)) - symlog(y[:, t])) ** 2).sum(-1).mean()
        dyn = dyn + torch.clamp(model.kl(post.detach(), prior), min=cfg.free_nats).mean()
        rep = rep + torch.clamp(model.kl(post, prior.detach()), min=cfg.free_nats).mean()
        a_prev = a[:, t]
    parts = {k: v / L for k, v in (("recon", recon), ("pose", pose_l), ("kl_dyn", dyn), ("kl_rep", rep))}
    total = parts["recon"] + cfg.pose_scale * 1000.0 * parts["pose"] + cfg.kl_dyn * parts["kl_dyn"] \
        + cfg.kl_rep * parts["kl_rep"]
    return total, {k: float(v) for k, v in parts.items()}


def _save_atomic(obj, path: Path) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(data: str | Path, out: str | Path, steps: int = 30000, batch: int = 16, length: int = 32, lr: float = 1e-4,
          save_every: int = 500, seed: int = 0, device: str = "cpu", cfg: Config | None = None,
          max_episodes: int | None = None, max_minutes: float | None = None, log=print) -> dict:
    """Train (or resume from ``out/last.pt``) and return the final checkpoint dict.

    Stops early, after saving, once ``max_minutes`` have passed (for the 12-hour Kaggle limit); the next call
    continues. The data order is drawn from a saved generator, so a stopped and resumed run matches one straight run.
    """
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    cfg = cfg or Config()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    step = 0
    if last.exists():
        from modo_sim.checkpoints import trusted_resume_load

        st = trusted_resume_load(last, map_location=device)  # this run's own resume file
        cfg = Config(**st["cfg"])
    model = build(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-8)
    if last.exists():
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed from step {step}")
    episodes = load_episodes(data, max_episodes)
    t0 = time.time()

    def ckpt():
        return {"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}

    while step < steps:
        fr, ac, po = sample_batch(episodes, rng, batch, length)
        total, parts = loss_fn(model, fr, ac, po)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1000.0)
        opt.step()
        step += 1
        if step % max(1, save_every) == 0 or step == steps:
            _save_atomic(ckpt(), last)
            log(f"step {step}/{steps} " + " ".join(f"{k} {v:.3f}" for k, v in parts.items()))
            if max_minutes is not None and (time.time() - t0) / 60 > max_minutes and step < steps:
                log("time limit reached; rerun to continue")
                break
    return ckpt()


# --- benchmark adapter -----------------------------------------------------------------------------------------------

class DreamerV3WM(WorldModelAPI):
    """Fidelity Benchmark adapter: filter the context frames with the posterior, imagine with the prior's mode."""

    name = "dreamerv3_modo"
    context = 2
    batched = True

    def __init__(self, model=None) -> None:
        self._model = model
        if model is not None:
            self.context = int(model.cfg.context)

    @property
    def model(self):
        if self._model is None:
            ck = os.environ.get("MODO_DREAMERV3_CKPT")
            if not ck:
                raise RuntimeError("set MODO_DREAMERV3_CKPT to a checkpoint from benchmarks/external/dreamerv3_modo.py")
            from modo_sim.checkpoints import load_checkpoint

            st = load_checkpoint(ck)
            m = build(Config(**st["cfg"]))
            m.load_state_dict(st["model"])
            self._model = m.eval()
            self.context = int(m.cfg.context)
        return self._model

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions)[None])[0]

    def step(self, action):
        return self.step_batch(np.asarray(action, np.float32)[None])[0]

    def reset_batch(self, frames, actions, states=None):
        import torch

        m = self.model
        K = frames.shape[1]
        with torch.no_grad():
            x = preprocess(frames, m.cfg.img)
            B = x.shape[0]
            embed = m.enc(x.flatten(0, 1)).view(B, K, -1)
            h, z = m.initial(B, x.device)
            a_prev = torch.zeros(B, 2)
            poses = []
            for t in range(K):
                h, _ = m.img_step(h, z, a_prev)
                z = m.sample(m.obs_logits(h, embed[:, t]), mode=True)
                poses.append(m.read_pose(h, z).numpy())
                if t < K - 1:
                    a_prev = torch.as_tensor(np.asarray(actions[:, t], np.float32))
        self._h, self._z = h, z
        return unit_yaw(np.stack(poses, 1))

    def step_batch(self, actions):
        import torch

        m = self.model
        with torch.no_grad():
            a = torch.as_tensor(np.clip(np.asarray(actions, np.float32), -1, 1)).reshape(-1, 2)
            h, prior = m.img_step(self._h, self._z, a)
            z = m.sample(prior, mode=True)
            self._h, self._z = h, z
            return unit_yaw(m.read_pose(h, z).numpy())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="folder with chunk_*/episode_*.npz (rgb, state, action)")
    p.add_argument("--out", required=True, help="output folder (last.pt; a rerun resumes from it)")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=32, help="frames per training window")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None, help="stop (after saving) once this time has passed")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.device is None:
        import torch

        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    train(a.data, a.out, a.steps, a.batch, a.length, a.lr, a.save_every, a.seed, a.device,
          max_episodes=a.max_episodes, max_minutes=a.max_minutes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
