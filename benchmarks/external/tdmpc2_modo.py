# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A TD-MPC2-style latent world model trained on Modo's Push-T data and scored through ``load_world_model``.

TD-MPC2 (Hansen, Su, Wang, ICLR 2024; code https://github.com/nicklashansen/tdmpc2, MIT licence) learns an implicit
latent world model: an encoder maps observations to a latent ``z`` normalised with SimNorm, and an MLP dynamics model
predicts the next latent from ``z`` and the action. It is trained with a latent consistency loss (predicted latents
against the encoded next observations, weighted by ``rho ** t`` over a short horizon) next to reward and value
losses. This file builds the encoder (TD-MPC2's 64 x 64 conv encoder, ``layers.enc``) and the dynamics
(``layers.mlp`` with ``layers.SimNorm``) from the official code, downloaded at run time and imported from its own
folder (nothing is copied into Modo). It trains them on Modo episodes with the consistency loss and, in place of
reward and value heads (the benchmark scores dynamics, not returns), a pose read-out head (``layers.mlp``) on every
latent. The read-out also keeps the latents from collapsing without a reward signal.

The observation is the last two 64 x 64 frames stacked (6 channels), so the latent can carry velocity. TD-MPC2's
random-shift augmentation is used in training and skipped when the model is scored, so rollouts are deterministic.

    git clone https://github.com/nicklashansen/tdmpc2 && git -C tdmpc2 checkout 332f19e4aba4bffe2dc736f45ea7f7bdc585903a
    pip install tensordict
    python benchmarks/external/tdmpc2_modo.py train --repo tdmpc2 --data data/pusht_random --out runs/tdmpc2
    export MODO_TDMPC2_REPO=$PWD/tdmpc2 MODO_TDMPC2_CKPT=$PWD/runs/tdmpc2/last.pt
    python -m modo_sim.bench.check --world-model benchmarks.external.tdmpc2_modo:TDMPC2Modo
    modo-eval --world-model benchmarks.external.tdmpc2_modo:TDMPC2Modo --track mixed --workers 1

``benchmarks/external/tdmpc2_modo_kaggle.ipynb`` does the same on a free T4, with resume.
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_checkpoint, trusted_resume_load

POSE_IDX = [0, 1, 4, 5, 6, 7]
POS_SCALE = 0.315                     # metres -> about [-1, 1] for the read-out targets
TDMPC2_COMMIT = "332f19e4aba4bffe2dc736f45ea7f7bdc585903a"
DEFAULTS = {"latent_dim": 512, "num_channels": 32, "simnorm_dim": 8, "mlp_dim": 512, "enc_dim": 256,
            "num_enc_layers": 2, "task_dim": 0, "horizon": 3, "rho": 0.5, "consistency_coef": 20.0,
            "pose_coef": 1.0, "lr": 3e-4, "enc_lr_scale": 0.3, "grad_clip_norm": 20.0}


def tdmpc2_layers(repo: str | Path):
    """``common.layers`` of a TD-MPC2 checkout (the repository root or its ``tdmpc2`` folder)."""
    repo = Path(repo)
    root = repo / "tdmpc2" if (repo / "tdmpc2" / "common").is_dir() else repo
    if not (root / "common" / "layers.py").exists():
        raise FileNotFoundError(f"no TD-MPC2 code (common/layers.py) under {repo}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("common.layers")


def build(layers, cfg: dict):
    """Encoder, dynamics and read-out, each made with TD-MPC2's own layer functions."""
    from torch import nn

    ns = SimpleNamespace(**cfg, obs_shape={"rgb": (6, 64, 64)}, action_dim=2)
    encoder = layers.enc(ns, {})["rgb"]
    dynamics = layers.mlp(ns.latent_dim + 2, 2 * [ns.mlp_dim], ns.latent_dim, act=layers.SimNorm(ns))
    readout = layers.mlp(ns.latent_dim, [ns.mlp_dim], 6)
    return nn.ModuleDict({"encoder": encoder, "dynamics": dynamics, "readout": readout})


def encode(model, layers, obs, train: bool):
    """obs (B, 6, 64, 64) float in [0, 255] -> latents; the random shift runs only in training."""
    x = obs
    for m in model["encoder"]:
        if not train and isinstance(m, layers.ShiftAug):
            continue
        x = m(x)
    return x


def stack_obs(frames):
    """uint8 frames (..., T, 64, 64, 3) -> stacked pairs (..., T-1, 6, 64, 64) float: frame t-1 and t."""
    import torch

    f = torch.as_tensor(frames).float().movedim(-1, -3)                  # (..., T, 3, 64, 64)
    return torch.cat([f[..., :-1, :, :, :], f[..., 1:, :, :, :]], dim=-3)


def read_pose(model, z):
    """Latents -> poses (..., 6) in metres, with a unit (cos, sin)."""
    out = model["readout"](z)
    cs = out[..., 4:]
    return __import__("torch").cat([out[..., :4] * POS_SCALE, cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)], -1)


# ------------------------------------------------------------------------------------------------ data
def load_episodes(data: str | Path, max_episodes: int | None = None) -> dict:
    """Frames (N, 64, 64, 3) uint8, poses (N, 6), actions (N, 2) (zero after an episode's last frame), starts."""
    from modo_sim.neural.world_model import preprocess_frames

    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    frames, poses, actions, starts = [], [], [], [0]
    for p in paths:
        with np.load(p) as z:
            rgb, s, a = z["rgb"], z["state"].astype(np.float32), z["action"].astype(np.float32)
        frames.append(preprocess_frames(rgb, 64))
        poses.append(s[:, POSE_IDX])
        act = np.zeros((len(s), 2), np.float32)
        act[:min(len(a), len(s))] = a[:len(s)]
        actions.append(act)
        starts.append(starts[-1] + len(s))
    return {"frames": np.concatenate(frames), "poses": np.concatenate(poses), "actions": np.concatenate(actions),
            "starts": np.array(starts)}


def window_starts(starts: np.ndarray, length: int) -> np.ndarray:
    out = [np.arange(a, b - length + 1) for a, b in zip(starts[:-1], starts[1:]) if b - a >= length]
    if not out:
        raise ValueError(f"no episode has {length} frames")
    return np.concatenate(out)


def losses(model, layers, frames, actions, poses, cfg: dict, train: bool = True):
    """TD-MPC2's latent consistency loss plus the pose read-out loss on one batch of windows.

    frames (B, H+2, 64, 64, 3) uint8, actions (B, H+2, 2) (``actions[:, t]`` follows frame t), poses (B, H+2, 6).
    """
    import torch
    import torch.nn.functional as F

    H = cfg["horizon"]
    obs = stack_obs(frames)                                              # (B, H+1, 6, 64, 64): times 1 .. H+1
    B = obs.shape[0]
    z_all = encode(model, layers, obs.flatten(0, 1), train).view(B, H + 1, -1)
    target = z_all.detach()
    z = z_all[:, 0]
    consistency, pose = 0.0, 0.0
    norm = lambda p: torch.cat([p[..., :4] / POS_SCALE, p[..., 4:]], -1)  # noqa: E731
    pose = F.mse_loss(model["readout"](z_all), norm(poses[:, 1:]))
    for t in range(H):
        z = model["dynamics"](torch.cat([z, actions[:, 1 + t]], -1))
        consistency = consistency + F.mse_loss(z, target[:, t + 1]) * cfg["rho"] ** t
        pose = pose + F.mse_loss(model["readout"](z), norm(poses[:, 2 + t])) * cfg["rho"] ** t
    consistency = consistency / H
    total = cfg["consistency_coef"] * consistency + cfg["pose_coef"] * pose
    return total, {"consistency": float(consistency.detach()), "pose": float(pose.detach())}


def train(repo, data, out, steps: int = 30000, batch: int = 256, max_episodes: int | None = None, seed: int = 0,
          device: str | None = None, save_every: int = 1000, layers=None, log=print, **overrides) -> dict:
    """Train and save ``out/last.pt`` every ``save_every`` steps; calling again with the same ``out`` resumes."""
    import torch

    layers = layers or tdmpc2_layers(repo)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "last.pt"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = trusted_resume_load(ck) if ck.exists() else None   # this run's own resume file
    cfg = st["config"] if st else {**DEFAULTS, **overrides}
    d = load_episodes(data, max_episodes)
    torch.manual_seed(seed)
    model = build(layers, cfg).to(device)
    groups = [{"params": model["encoder"].parameters(), "lr": cfg["lr"] * cfg["enc_lr_scale"]},
              {"params": list(model["dynamics"].parameters()) + list(model["readout"].parameters())}]
    opt = torch.optim.Adam(groups, lr=cfg["lr"])
    rng = np.random.default_rng(seed)
    step = 0
    if st:
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed at step {step}")
    L = cfg["horizon"] + 2
    wins = window_starts(d["starts"], L)
    frames, acts, poses = (torch.from_numpy(d[k]) for k in ("frames", "actions", "poses"))
    offs = torch.arange(L)

    def save():
        tmp = ck.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg, "step": step,
                    "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "tdmpc2_commit": TDMPC2_COMMIT}, tmp)
        tmp.replace(ck)

    hist, t0 = [], time.time()
    model.train()
    while step < steps:
        idx = torch.as_tensor(rng.choice(wins, batch))[:, None] + offs
        loss, parts = losses(model, layers, frames[idx].to(device), acts[idx].to(device), poses[idx].to(device), cfg)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
        opt.step()
        step += 1
        hist.append(parts)
        if step % save_every == 0 or step == steps:
            save()
            m = {k: float(np.mean([h[k] for h in hist[-100:]])) for k in parts}
            log(f"step {step}/{steps} " + " ".join(f"{k} {v:.5f}" for k, v in m.items()) + f" ({time.time() - t0:.0f} s)")
    if not ck.exists():
        save()
    return {"losses": hist, "step": step}


# ------------------------------------------------------------------------------------------------ adapter
class TDMPC2Modo(WorldModelAPI):
    """The trained encoder, dynamics and read-out as a benchmark world model (batched)."""

    name = "tdmpc2_modo"
    context = 2

    def __init__(self, ckpt: str | Path | None = None, repo: str | Path | None = None, layers=None) -> None:

        ckpt = ckpt or os.environ.get("MODO_TDMPC2_CKPT")
        if not ckpt:
            raise RuntimeError("set MODO_TDMPC2_CKPT to a checkpoint made by benchmarks/external/tdmpc2_modo.py train")
        if layers is None:
            repo = repo or os.environ.get("MODO_TDMPC2_REPO")
            if not repo:
                raise RuntimeError("set MODO_TDMPC2_REPO to a clone of https://github.com/nicklashansen/tdmpc2")
            layers = tdmpc2_layers(repo)
        self.layers = layers
        st = load_checkpoint(ckpt)   # weights_only=True; refuses files that need full unpickling
        self.model = build(layers, st["config"])
        self.model.load_state_dict(st["state_dict"])
        self.model.eval()

    def reset_batch(self, frames, actions, states=None):
        import torch

        from modo_sim.neural.world_model import preprocess_frames

        frames = np.asarray(frames, np.uint8)
        B, K = frames.shape[:2]
        small = preprocess_frames(frames.reshape(B * K, *frames.shape[2:]), 64).reshape(B, K, 64, 64, 3)
        small = np.concatenate([small[:, :1], small], 1)                  # the first frame is paired with itself
        with torch.no_grad():
            obs = stack_obs(small)                                        # (B, K, 6, 64, 64)
            z = encode(self.model, self.layers, obs.flatten(0, 1), False).view(B, K, -1)
            poses = read_pose(self.model, z)
        self.z = z[:, -1].clone()
        return poses.numpy().astype(np.float32)

    def step_batch(self, actions):
        import torch

        a = torch.as_tensor(np.clip(np.asarray(actions, np.float32).reshape(-1, 2), -1, 1))
        with torch.no_grad():
            self.z = self.model["dynamics"](torch.cat([self.z, a], -1))
            return read_pose(self.model, self.z).numpy().astype(np.float32)

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions, np.float32).reshape(1, -1, 2))[0]

    def step(self, action):
        return self.step_batch(np.asarray(action, np.float32).reshape(1, 2))[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on Modo episodes (resumes from <out>/last.pt)")
    t.add_argument("--repo", required=True, help="clone of https://github.com/nicklashansen/tdmpc2")
    t.add_argument("--data", required=True, help="folder with chunk_*/episode_*.npz (rgb, state, action)")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--max-episodes", type=int, default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    t.add_argument("--save-every", type=int, default=1000)
    a = p.parse_args(argv)
    train(a.repo, a.data, a.out, steps=a.steps, batch=a.batch, max_episodes=a.max_episodes, seed=a.seed,
          device=a.device, save_every=a.save_every)
    return 0


if __name__ == "__main__":
    sys.exit(main())
