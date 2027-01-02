# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeWorldModel (LeWM) trained on Modo's Push-T data and scored through ``load_world_model``.

LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero, arXiv:2603.19312; code
https://github.com/lucas-maes/le-wm, MIT) is a small JEPA world model: a ViT-tiny encoder maps each frame to a
192-number embedding, and a transformer predictor, conditioned on embedded action chunks, predicts the next
embedding. It is trained end to end from pixels with a next-embedding loss plus SIGReg, a regulariser that keeps
the embeddings Gaussian.

The le-wm code is downloaded at run time and imported from its own folder (nothing is copied into Modo). Its
training script reads stable-worldmodel datasets, so ``train`` below builds the same model from le-wm's own
classes (``jepa.JEPA``, ``module.ARPredictor``, ``module.Embedder``, ``module.MLP``, ``module.SIGReg``, and the
same ViT-tiny encoder through ``transformers``) and trains it with the same loss on Modo episodes
(``clickpclick/modo-pusht``). A small read-out from the embedding to Modo's 6-number pose is trained after it.
Both are saved in one bundle file.

Train (GPU; ``benchmarks/external/lewm_modo_kaggle.ipynb`` does it on a free T4), then score::

    git clone https://github.com/lucas-maes/le-wm
    pip install transformers einops
    python benchmarks/external/lewm_modo.py train --repo le-wm --data data/pusht_random --out lewm_modo.pt
    export MODO_LEWM_REPO=$PWD/le-wm MODO_LEWM_BUNDLE=$PWD/lewm_modo.pt
    python -m modo_sim.bench.check --world-model benchmarks.external.lewm_modo:LeWM
    modo-eval --world-model benchmarks.external.lewm_modo:LeWM --track mixed --workers 1

How the adapter runs the model inside the benchmark: the context frame is resized to the training image size
and encoded; Modo's 20 ms delta actions are collected in chunks of ``frameskip`` (the model's step, as in le-wm's
Push-T setup), normalised with the training statistics and passed to the predictor with the last
``history_size`` embeddings. Between model steps the pusher is dead-reckoned from the commanded moves and the
block keeps the last read-out pose. Because the model is trained on Modo's own data, no coordinate or timing
conversion to another simulator is needed.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_resume_state

MODO_ACTION_M = 0.02
HALF = 0.315
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULTS = {"frameskip": 5, "history_size": 3, "img_size": 224, "embed_dim": 192, "sigreg_weight": 0.09,
            "lr": 5e-5, "weight_decay": 1e-3}


# ------------------------------------------------------------------------------------------------ data
def sequences(episodes: list[dict], frameskip: int, history: int, num_preds: int = 1):
    """Training windows from Modo episodes (each ``{"rgb", "state", "action"}`` as saved by ``modo_sim.data``).

    A window has ``history + num_preds`` frames ``frameskip`` steps apart and, for each frame, the
    ``frameskip`` delta actions that follow it, flattened (``frameskip * 2`` numbers), as le-wm does.
    Returns (episode index, start step) pairs; ``window`` reads one.
    """
    n = history + num_preds
    out = []
    for e, ep in enumerate(episodes):
        T = len(ep["action"])
        for t in range(0, T - n * frameskip + 1):
            out.append((e, t))
    return out


def window(ep: dict, t: int, frameskip: int, n: int):
    """Frames (n, H, W, 3), action chunks (n, frameskip * 2) and states (n, 11) of one window."""
    idx = t + frameskip * np.arange(n)
    acts = np.stack([ep["action"][i:i + frameskip].reshape(-1) for i in idx])
    return ep["rgb"][idx], acts.astype(np.float32), ep["state"][idx].astype(np.float32)


def pose_of(states: np.ndarray) -> np.ndarray:
    """Modo's 6-number pose from 11-number states: pusher x, y, block x, y, cos and sin of the yaw."""
    s = np.asarray(states, np.float32)
    return np.concatenate([s[..., 0:2], s[..., 4:6], s[..., 6:8]], -1)


def unit_yaw(pose: np.ndarray) -> np.ndarray:
    """Scale the (cos, sin) of the yaw to unit length, as the benchmark expects."""
    pose = np.array(pose, np.float32)
    n = np.linalg.norm(pose[..., 4:6], axis=-1, keepdims=True)
    pose[..., 4:6] = np.where(n > 1e-6, pose[..., 4:6] / np.maximum(n, 1e-6), [1.0, 0.0])
    return pose


def preprocess(frames, img_size: int):
    """uint8 (..., H, W, 3) -> float tensor (..., 3, img_size, img_size), ImageNet-normalised (as le-wm)."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.ascontiguousarray(frames))
    lead = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).reshape(*lead, 3, img_size, img_size)


# ------------------------------------------------------------------------------------------------ model
def _repo_module(repo: str, name: str):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return importlib.import_module(name)


def build_lewm(repo: str, action_dim: int, img_size: int = 224, embed_dim: int = 192, history: int = 3):
    """LeWM as in le-wm's ``config/train/model/lewm.yaml``, built from le-wm's own classes.

    The encoder is the ViT-tiny (patch 14, no pre-training) that stable-pretraining's ``vit_hf`` makes, built
    directly with ``transformers`` so stable-pretraining is not needed.
    """
    import torch
    from transformers import ViTConfig, ViTModel

    jepa, module = _repo_module(repo, "jepa"), _repo_module(repo, "module")
    enc = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                             image_size=img_size, patch_size=14), add_pooling_layer=False, use_mask_token=False)
    enc.config.interpolate_pos_encoding = True
    bn = functools.partial(torch.nn.BatchNorm1d)
    return jepa.JEPA(
        encoder=enc,
        predictor=module.ARPredictor(num_frames=history, input_dim=embed_dim, hidden_dim=embed_dim,
                                     output_dim=embed_dim, depth=6, heads=16, mlp_dim=2048, dim_head=64,
                                     dropout=0.1, emb_dropout=0.0),
        action_encoder=module.Embedder(input_dim=action_dim, emb_dim=embed_dim),
        projector=module.MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn),
        pred_proj=module.MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn),
    )


def readout_net(embed_dim: int = 192):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 6))


# ------------------------------------------------------------------------------------------------ adapter
class LeWMBackend:
    """encode / predict / readout for a trained bundle."""

    def __init__(self, repo: str, bundle: str | Path, device: str = "cpu") -> None:
        import torch

        b = torch.load(bundle, map_location=device, weights_only=True)
        self.cfg = c = dict(b["config"])
        self.model = build_lewm(repo, 2 * c["frameskip"], c["img_size"], c["embed_dim"], c["history_size"]).to(device)
        self.model.load_state_dict(b["model"])
        self.model.eval()
        self.ro = readout_net(c["embed_dim"]).to(device)
        self.ro.load_state_dict(b["readout"])
        self.ro.eval()
        self.a_mean, self.a_std = b["action_mean"].float(), b["action_std"].float()
        self.device = device
        self.frameskip, self.history = c["frameskip"], c["history_size"]

    def encode(self, frames):
        import torch

        with torch.no_grad():
            px = preprocess(frames, self.cfg["img_size"])[None].to(self.device)
            emb = self.model.encode({"pixels": px})["emb"]
        return {"emb": emb, "act": None}

    def predict(self, st, chunk):
        import torch

        with torch.no_grad():
            a = (torch.as_tensor(np.asarray(chunk, np.float32).reshape(1, 1, -1)) - self.a_mean) / self.a_std
            act = a if st["act"] is None else torch.cat([st["act"], a], 1)
            emb = st["emb"]
            n = min(self.history, emb.shape[1])
            act_emb = self.model.action_encoder(act[:, -n:].to(self.device))
            pred = self.model.predict(emb[:, -n:], act_emb)[:, -1:]
            return {"emb": torch.cat([emb, pred], 1)[:, -self.history:], "act": act[:, -(self.history - 1):]
                    if self.history > 1 else None}

    def readout(self, st):
        import torch

        with torch.no_grad():
            return unit_yaw(self.ro(st["emb"][0]).cpu().numpy())


class LeWM(WorldModelAPI):
    """Modo's world-model interface on top of a trained LeWM bundle (or any backend with the same methods)."""

    name = "lewm (trained on Modo Push-T)"
    context = 1

    def __init__(self, backend=None) -> None:
        self._backend = backend

    @property
    def backend(self):
        if self._backend is None:
            repo, bundle = os.environ.get("MODO_LEWM_REPO"), os.environ.get("MODO_LEWM_BUNDLE")
            if not repo or not Path(repo, "jepa.py").exists():
                raise RuntimeError("set MODO_LEWM_REPO to a clone of https://github.com/lucas-maes/le-wm")
            if not bundle or not Path(bundle).exists():
                raise RuntimeError("set MODO_LEWM_BUNDLE to a bundle made by `lewm_modo.py train`")
            self._backend = LeWMBackend(repo, bundle)
        return self._backend

    def reset(self, frames, actions, states=None):
        self.state = self.backend.encode(np.asarray(frames))
        poses = np.asarray(self.backend.readout(self.state), np.float64)
        self.pose = poses[-1].copy()
        self.pending: list[np.ndarray] = []
        return poses.astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        self.pending.append(a)
        lim = HALF - 0.01
        self.pose[:2] = np.clip(self.pose[:2] + a * MODO_ACTION_M, -lim, lim)
        if len(self.pending) == self.backend.frameskip:
            self.state = self.backend.predict(self.state, np.stack(self.pending))
            self.pose[2:] = np.asarray(self.backend.readout(self.state), np.float64)[-1, 2:]
            self.pending = []
        return self.pose.astype(np.float32)

    # Episodes share one backend (the model weights) instead of the base class's deep copy per episode.
    def reset_batch(self, frames, actions, states=None):
        self._episodes = [type(self)(self.backend) for _ in range(len(frames))]
        return np.stack([m.reset(f, a) for m, f, a in zip(self._episodes, frames, actions)])

    def step_batch(self, actions):
        return np.stack([m.step(a) for m, a in zip(self._episodes, actions)])


# ------------------------------------------------------------------------------------------------ training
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
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state(state):
    """An RNG state as the CPU byte tensor that torch expects, wherever it was loaded."""
    import torch
    return state.detach().to("cpu", torch.uint8)


def train(repo: str, data: str | Path, out: str | Path, epochs: int = 10, batch: int = 64,
          max_episodes: int | None = None, readout_epochs: int = 20, device: str | None = None,
          seed: int = 0, log=print, ckpt: str | Path | None = None, max_minutes: float | None = None,
          **overrides) -> dict | None:
    """Train LeWM (le-wm's loss) and a pose read-out on Modo episodes; save the bundle to ``out``.

    With ``ckpt``, the model, optimiser and random-number states are saved after every epoch and a later call
    with the same file resumes from the last finished epoch, giving the same result as an uninterrupted run.
    With ``max_minutes``, training stops after the first epoch that ends past that time, saves the checkpoint
    and returns ``None`` (call again to continue); the read-out is trained only once every epoch is done.
    """
    import torch

    cfg = {**DEFAULTS, **overrides}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    eps = load_episodes(data, max_episodes)
    F_, H = cfg["frameskip"], cfg["history_size"]
    n = H + 1
    wins = sequences(eps, F_, H)
    acts_all = np.concatenate([ep["action"][: len(ep["action"]) // F_ * F_].reshape(-1, 2 * F_) for ep in eps])
    a_mean = torch.tensor(acts_all.mean(0, keepdims=True)[None])
    a_std = torch.tensor(acts_all.std(0, keepdims=True)[None] + 1e-6)
    model = build_lewm(repo, 2 * F_, cfg["img_size"], cfg["embed_dim"], H).to(device)
    sigreg = _repo_module(repo, "module").SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    log(f"{len(eps)} episodes, {len(wins)} windows of {n} frames, {F_} steps apart; device {device}")
    ckpt = Path(ckpt) if ckpt else None
    start, t_start = 0, time.time()
    run_key = {"epochs": epochs, "batch": batch, "max_episodes": max_episodes, "seed": seed, "config": cfg,
               "windows": len(wins)}
    if ckpt is not None and ckpt.exists():
        st = load_resume_state(ckpt, map_location=device)   # this run's own resume file (optimiser and RNG states)
        if st["run_key"] != run_key:
            raise ValueError(f"{ckpt} was made with other settings: {st['run_key']} (now {run_key})")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["np_rng"]
        # map_location moves every tensor to the training device, but RNG states must be CPU byte tensors
        torch.set_rng_state(_rng_state(st["torch_rng"]))
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([_rng_state(r) for r in st["cuda_rng"]])
        start = st["epoch"]
        log(f"resumed from {ckpt} after epoch {start}/{epochs}")
    for epoch in range(start, epochs):
        model.train()
        order = rng.permutation(len(wins))
        tot = 0.0
        for i in range(0, len(order) - batch + 1, batch):
            fr, ac = zip(*[window(eps[e], t, F_, n)[:2] for e, t in (wins[j] for j in order[i:i + batch])])
            px = preprocess(np.stack(fr), cfg["img_size"]).to(device)
            act = ((torch.as_tensor(np.stack(ac)) - a_mean) / a_std).to(device)
            outp = model.encode({"pixels": px, "action": act})
            emb, act_emb = outp["emb"], outp["act_emb"]
            pred = model.predict(emb[:, :H], act_emb[:, :H])
            loss = (pred - emb[:, 1:]).pow(2).mean() + cfg["sigreg_weight"] * sigreg(emb.transpose(0, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        log(f"epoch {epoch + 1}/{epochs}: loss {tot / max(1, len(order) // batch):.4f}")
        if ckpt is not None:
            _save_atomic({"run_key": run_key, "epoch": epoch + 1, "model": model.state_dict(),
                          "opt": opt.state_dict(), "np_rng": rng.bit_generator.state,
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, ckpt)
        if max_minutes is not None and epoch + 1 < epochs and (time.time() - t_start) / 60 > max_minutes:
            log(f"stopped after epoch {epoch + 1}/{epochs} ({max_minutes} min limit); run again to resume")
            return None
    model.eval()
    ro = readout_net(cfg["embed_dim"]).to(device)
    ro_opt = torch.optim.AdamW(ro.parameters(), lr=1e-3, weight_decay=1e-4)
    poses = torch.as_tensor(np.concatenate([pose_of(ep["state"]) for ep in eps]))
    embs = []
    with torch.no_grad():  # episode by episode, so the frames are never copied into one large array
        for ep in eps:
            for i in range(0, len(ep["rgb"]), 256):
                px = preprocess(ep["rgb"][i:i + 256], cfg["img_size"])[:, None].to(device)
                embs.append(model.encode({"pixels": px})["emb"][:, 0].cpu())
    embs = torch.cat(embs)
    if len(embs) != len(poses):
        raise ValueError(f"{len(embs)} frame embeddings for {len(poses)} poses")
    for _ in range(readout_epochs):
        perm = torch.randperm(len(embs))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            loss = (ro(embs[j].to(device)) - poses[j].to(device)).pow(2).mean()
            ro_opt.zero_grad()
            loss.backward()
            ro_opt.step()
    bundle = {"config": cfg, "model": {k: v.cpu() for k, v in model.state_dict().items()},
              "readout": {k: v.cpu() for k, v in ro.state_dict().items()},
              "action_mean": a_mean, "action_std": a_std}
    torch.save(bundle, out)
    log(f"saved {out}")
    return bundle


def main(argv: list[str] | None = None) -> int:
    """Command line: ``train``."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train LeWM and its read-out on Modo episodes")
    t.add_argument("--repo", required=True, help="clone of https://github.com/lucas-maes/le-wm")
    t.add_argument("--data", required=True, help="folder of Modo episodes (chunk_*/episode_*.npz)")
    t.add_argument("--out", default="lewm_modo.pt")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--max-episodes", type=int, default=None)
    t.add_argument("--frameskip", type=int, default=DEFAULTS["frameskip"])
    t.add_argument("--history-size", type=int, default=DEFAULTS["history_size"])
    t.add_argument("--img-size", type=int, default=DEFAULTS["img_size"])
    t.add_argument("--ckpt", default=None, help="checkpoint file saved after every epoch; an existing one resumes")
    t.add_argument("--max-minutes", type=float, default=None, help="stop (and save) after the epoch past this time")
    a = p.parse_args(argv)
    done = train(a.repo, a.data, a.out, a.epochs, a.batch, a.max_episodes, frameskip=a.frameskip,
                 history_size=a.history_size, img_size=a.img_size, ckpt=a.ckpt, max_minutes=a.max_minutes)
    if done is None:
        print(json.dumps({"stopped": True, "ckpt": a.ckpt}))
        return 3
    print(json.dumps({"bundle": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
