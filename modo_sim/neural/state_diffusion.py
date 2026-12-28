# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] A small diffusion model of Push-T state dynamics: a third world-model family (#474).

The other families in the repo predict the next state deterministically (the MLP world model, the ensemble, the
ridge and k-NN models) or through a latent state (RSSM, JEPA adapters). This one *samples* the next state: a
denoising network learns the distribution of the one-step change of the 11-D state, given the state and the
delta action, and a rollout draws one sample per step. It trains on CPU in minutes.

* **Inputs and targets** are those of the block-frame variant of ``modo_sim.neural.simple_dynamics``: the pusher,
  velocities and action rotated into the block's frame (9 numbers), and the change of pusher position and velocity,
  block position, yaw, block velocity and yaw rate (10 numbers), both standardised on the training data.
* **Denoiser**: an MLP on (noisy target, inputs, embedding of the noise level) that predicts the added noise, with
  a cosine noise schedule of ``train_steps`` levels (Nichol and Dhariwal, 2021, "Improved Denoising Diffusion
  Probabilistic Models", ICML).
* **Sampling**: deterministic DDIM updates (Song, Meng and Ermon, 2021, "Denoising Diffusion Implicit Models",
  ICLR) over ``sample_steps`` evenly spaced noise levels, starting from Gaussian noise. The predicted clean target
  is clipped to five training standard deviations at every update, as is usual for diffusion sampling, so an
  undertrained model cannot make one step's change explode. The starting noise comes
  from one ``torch.Generator`` per episode, seeded with ``seed`` at every ``reset``: the same context and actions
  give the same rollout, and a batch gives the same rollouts as one episode at a time.

Adapters: ``StateDiffusionWM`` (image tracks, not privileged; the start state is read from the context frames
with the standard pose reader, velocities by finite difference) and ``StateDiffusionStateWM`` (state tracks; it
starts from the last true context state).

    python training/generate_dataset.py --policy random --episodes 1000 --out data/pusht_random
    python training/train_state_diffusion.py --data data/pusht_random --out runs/state_diffusion --steps 20000
    MODO_STATE_DIFFUSION_CKPT=runs/state_diffusion/last.pt \\
        modo-eval --track quick --world-model modo_sim.neural.state_diffusion:StateDiffusionWM

Training saves ``<out>/last.pt`` every ``save_every`` steps; the same command resumes from it.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI
from modo_sim.neural import simple_dynamics as sd

CKPT_ENV = "MODO_STATE_DIFFUSION_CKPT"
FEATURES = "block"
N_IN, N_OUT = 9, 10
CLIP = 5.0                   # the predicted clean target is clipped to +-5 training standard deviations


@dataclass
class DiffusionConfig:
    hidden: int = 256
    layers: int = 3
    train_steps: int = 100       # noise levels of the training schedule
    sample_steps: int = 5        # DDIM steps per imagined step
    seed: int = 0                # seed of each episode's sampling noise


def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def alpha_bar(train_steps: int):
    """Cumulative signal level of the cosine schedule at levels 0..train_steps (1 at level 0)."""
    torch, _ = _torch()
    s = 0.008
    t = torch.arange(train_steps + 1, dtype=torch.float64) / train_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0).float()


def build(cfg: DiffusionConfig):
    """The denoiser: (noisy target, inputs, level embedding) -> predicted noise."""
    torch, nn = _torch()

    class Denoiser(nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            d = N_OUT + N_IN + 16
            for _ in range(cfg.layers):
                layers += [nn.Linear(d, cfg.hidden), nn.SiLU()]
                d = cfg.hidden
            layers.append(nn.Linear(d, N_OUT))
            self.net = nn.Sequential(*layers)
            self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), 8)))
            for name in ("x_mu", "x_sd", "y_mu", "y_sd"):
                self.register_buffer(name, torch.zeros(N_IN if name[0] == "x" else N_OUT))

        def embed(self, level):
            a = level[:, None].float() / cfg.train_steps * self.freqs[None]
            return torch.cat([torch.sin(a), torch.cos(a)], 1)

        def forward(self, y_noisy, x, level):
            return self.net(torch.cat([y_noisy, x, self.embed(level)], 1))

    return Denoiser()


def sample(model, x, cfg: DiffusionConfig, generators) -> Any:
    """DDIM samples of the standardised targets for standardised inputs ``x`` (B, 9); one generator per row."""
    torch, _ = _torch()
    ab = alpha_bar(cfg.train_steps)
    levels = np.linspace(cfg.train_steps, 0, cfg.sample_steps + 1).round().astype(int)
    y = torch.stack([torch.randn(N_OUT, generator=g) for g in generators])
    with torch.no_grad():
        for t, t_next in zip(levels[:-1], levels[1:]):
            eps = model(y, x, torch.full((len(y),), int(t)))
            a_t, a_n = ab[t], ab[t_next]
            y0 = ((y - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-CLIP, CLIP)
            eps = (y - a_t.sqrt() * y0) / (1 - a_t).sqrt()
            y = a_n.sqrt() * y0 + (1 - a_n).sqrt() * eps
    return y


def train(data, out, cfg: DiffusionConfig | None = None, steps: int = 20000, batch: int = 512, lr: float = 1e-3,
          max_episodes: int | None = None, seed: int = 0, save_every: int = 1000, log=print) -> dict:
    """Train the denoiser and save ``out/last.pt`` every ``save_every`` steps; a later call resumes from it."""
    torch, _ = _torch()
    from modo_sim.checkpoints import trusted_resume_load

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "last.pt"
    st = trusted_resume_load(ck) if ck.exists() else None   # this run's own resume file
    if st is not None:
        cfg = DiffusionConfig(**st["config"])
    cfg = cfg or DiffusionConfig()
    X, Y = sd.transitions(sd.load_episodes(data, max_episodes), FEATURES)
    torch.manual_seed(seed)
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)       # the training noise
    step = 0
    if st is not None:
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        gen.set_state(st["noise_rng"])
        log(f"resumed at step {step}")
    else:
        sdv = Y.std(0)
        model.x_mu.copy_(torch.as_tensor(X.mean(0)))
        model.x_sd.copy_(torch.as_tensor(np.where(X.std(0) > 1e-9, X.std(0), 1.0)))
        model.y_mu.copy_(torch.as_tensor(Y.mean(0)))
        model.y_sd.copy_(torch.as_tensor(np.where(sdv > 1e-9, sdv, 1.0)))
    Xt = (torch.as_tensor(X, dtype=torch.float32) - model.x_mu) / model.x_sd
    Yt = (torch.as_tensor(Y, dtype=torch.float32) - model.y_mu) / model.y_sd
    ab = alpha_bar(cfg.train_steps)

    def save():
        tmp = ck.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
                    "step": step, "rng": rng.bit_generator.state, "noise_rng": gen.get_state(),
                    "transitions": int(len(X))}, tmp)
        tmp.replace(ck)

    losses, t0 = [], time.time()
    model.train()
    while step < steps:
        idx = torch.as_tensor(rng.integers(0, len(Xt), batch))
        lev = torch.as_tensor(rng.integers(1, cfg.train_steps + 1, batch))
        noise = torch.randn(batch, N_OUT, generator=gen)
        a = ab[lev][:, None]
        y_noisy = a.sqrt() * Yt[idx] + (1 - a).sqrt() * noise
        loss = ((model(y_noisy, Xt[idx], lev) - noise) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        losses.append(float(loss.detach()))
        if step % save_every == 0 or step == steps:
            save()
            log(f"step {step}/{steps} loss {np.mean(losses[-50:]):.4f} ({time.time() - t0:.0f} s)")
    if not ck.exists():
        save()
    return {"losses": losses, "step": step}


def load(path) -> tuple[Any, DiffusionConfig]:
    """The denoiser and its config from a ``last.pt`` written by ``train``."""
    from modo_sim.checkpoints import load_checkpoint

    st = load_checkpoint(path)
    if "config" not in st or "state_dict" not in st:
        raise ValueError(f"{path} is not a checkpoint from training/train_state_diffusion.py")
    cfg = DiffusionConfig(**st["config"])
    model = build(cfg)
    model.load_state_dict(st["state_dict"])
    model.eval()
    return model, cfg


class StateDiffusionWM(WorldModelAPI):
    """[EXPERIMENTAL] Sampled state dynamics, started from the poses read from the context frames."""

    name = "state_diffusion"
    context = 2
    batched = True

    def __init__(self, ckpt: str | Path | None = None) -> None:
        ckpt = ckpt or os.environ.get(CKPT_ENV)
        if not ckpt:
            raise RuntimeError(f"set {CKPT_ENV} to a last.pt made by training/train_state_diffusion.py")
        self.model, self.cfg = load(ckpt)
        self.S = np.zeros((0, 11))
        self.gens: list = []

    def __deepcopy__(self, memo):
        """Copies share the network (read-only); the imagined state and the noise generators are copied."""
        torch, _ = _torch()
        new = copy.copy(self)
        new.S = self.S.copy()
        new.gens = []
        for g in self.gens:
            c = torch.Generator()
            c.set_state(g.get_state())
            new.gens.append(c)
        return new

    def _start(self, frames, states):
        from modo_sim.bench.pose_reader import read_pose

        poses, prev = [], None
        for f in frames:
            prev = read_pose(np.asarray(f), prev)
            poses.append(prev)
        p = np.stack(poses)
        return sd.state_from_poses(p), p

    def reset_batch(self, frames, actions, states=None):
        torch, _ = _torch()
        starts = [self._start(frames[b], None if states is None else states[b]) for b in range(len(frames))]
        self.S = np.stack([s for s, _ in starts])
        self.gens = [torch.Generator().manual_seed(int(self.cfg.seed)) for _ in starts]
        return np.stack([p for _, p in starts]).astype(np.float32)

    def step_batch(self, actions):
        torch, _ = _torch()
        a = np.clip(np.asarray(actions, np.float64).reshape(len(self.S), 2), -1, 1)
        x = torch.as_tensor(sd.inputs(self.S, a, FEATURES), dtype=torch.float32)
        m = self.model
        y = sample(m, (x - m.x_mu) / m.x_sd, self.cfg, self.gens) * m.y_sd + m.y_mu
        self.S = sd.apply(self.S, y.double().numpy(), FEATURES)
        return self.S[:, POSE_IDX].astype(np.float32)

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions)[None],
                                None if states is None else np.asarray(states)[None])[0]

    def step(self, action):
        return self.step_batch(np.asarray(action)[None])[0]


class StateDiffusionStateWM(StateDiffusionWM):
    """[EXPERIMENTAL] The same model on the state tracks: started from the last true context state (11-D)."""

    name = "state_diffusion_state"
    state_context = True

    def _start(self, frames, states):
        if states is None:
            raise ValueError("StateDiffusionStateWM reads the context states: run it on a state track "
                             "(modo-eval --track quick-state or mixed-state)")
        s = np.asarray(states, np.float64)
        return s[-1].copy(), s[:, POSE_IDX].copy()


__all__ = ["DiffusionConfig", "StateDiffusionStateWM", "StateDiffusionWM", "alpha_bar", "build", "load", "sample",
           "train"]
