# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2-AC (action-conditioned video JEPA) fine-tuned on Modo's Push-T data, scored on the Benchmark (#259).

V-JEPA 2-AC (Assran et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and
Planning", 2025, arXiv:2506.09985) is a frozen V-JEPA 2 ViT-g video encoder plus a frame-causal transformer
predictor conditioned on actions and robot states, post-trained on DROID robot videos. This adapter:

1. builds the encoder and predictor from the user's clone of ``facebookresearch/vjepa2`` (``MODO_VJEPA2_REPO``;
   its commit is recorded in the bundle) and downloads the released checkpoint
   (``https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt``) at run time. Nothing is copied into Modo.
2. replaces the predictor's 7-D action and state input layers (DROID end-effector deltas and poses) with new 2-D
   layers for Modo: the action is the mean of ``frameskip`` Modo actions, the state the pusher position;
3. encodes Modo frames once with the frozen encoder (each 128 x 128 frame resized to 256 x 256 and repeated to
   fill one 2-frame tubelet, as V-JEPA 2-AC does for single images) and caches the tokens;
4. fine-tunes the predictor on the cached tokens with the paper's two L1 losses (teacher forcing and a short
   autoregressive rollout), and trains a small read-out from a token grid to Modo's 6-D pose.

Licences (checked December 2026): the vjepa2 repository README states that most of the project is MIT-licensed
(three data-augmentation files are Apache-2.0); the V-JEPA 2 encoder model cards on Hugging Face
(``facebook/vjepa2-vitg-fpc64-256``) state Apache-2.0. The 2-AC checkpoint has no separate licence statement; it is
released through the same repository. Modo stores no weights: only the fine-tuned bundle the user trains.

Inside the benchmark one model step covers ``frameskip`` Modo steps (5 by default, 0.1 s). Between model steps the
pusher is dead-reckoned from the actions and the block keeps its last read-out, as in ``lewm_modo.py``.

Usage (GPU; ``research/notebooks/runs/kaggle_vjepa2ac_gpu.ipynb`` runs it on a free T4):

    git clone https://github.com/facebookresearch/vjepa2 && pip install timm einops
    export MODO_VJEPA2_REPO=$PWD/vjepa2
    python benchmarks/external/vjepa2ac_modo.py encode --data data/pusht_random --cache /tmp/vjepa2_tokens
    python benchmarks/external/vjepa2ac_modo.py train --cache /tmp/vjepa2_tokens --out runs/vjepa2ac
    MODO_VJEPA2AC_BUNDLE=runs/vjepa2ac/last.pt modo-eval \\
        --world-model benchmarks.external.vjepa2ac_modo:VJepa2AC --track mixed --workers 1
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI

CKPT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt"
MODO_ACTION_M = 0.02          # 1.0 action = 2 cm per Modo step
HALF = 0.315                  # table half width
IMG = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULTS = {"frameskip": 5, "history": 4, "rollout": 2, "lr": 4.25e-5, "new_lr": 1e-3}


# --- backbone -------------------------------------------------------------------------------------------------------

def to_tubelets(frames, img: int = IMG):
    """uint8 frames (N, H, W, 3) -> (N, 3, 2, img, img): resized, normalised, each repeated as a 2-frame tubelet."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(frames), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    if x.shape[-1] != img:
        x = F.interpolate(x, size=(img, img), mode="bicubic", align_corners=False, antialias=True)
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    return x[:, :, None].expand(-1, -1, 2, -1, -1).contiguous()


def _repo_commit(repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_vjepa2_ac(repo: str, device: str = "cpu", pretrained: bool = True):
    """The V-JEPA 2-AC encoder and predictor from a vjepa2 clone, with 2-D Modo action and state layers.

    Returns ``(encoder, predictor, info)``. The encoder stays frozen. ``pretrained=False`` skips the download
    (random weights; for shape checks).
    """
    import torch

    if not Path(repo, "src", "hub", "backbones.py").exists():
        raise RuntimeError(f"{repo} is not a clone of https://github.com/facebookresearch/vjepa2")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.hub import backbones  # type: ignore[import-not-found]

    encoder, predictor = backbones.vjepa2_ac_vit_giant(pretrained=False)
    if pretrained:
        sd = torch.hub.load_state_dict_from_url(CKPT_URL, map_location="cpu")
        clean = getattr(backbones, "_clean_backbone_key", None)
        enc_sd, pred_sd = sd["encoder"], sd["predictor"]
        if clean is not None:
            enc_sd, pred_sd = clean(enc_sd), clean(pred_sd)
        encoder.load_state_dict(enc_sd, strict=False)
        predictor.load_state_dict(pred_sd, strict=True)
    pdim = predictor.action_encoder.out_features
    predictor.action_encoder = torch.nn.Linear(2, pdim)      # Modo: mean action of one model step
    predictor.state_encoder = torch.nn.Linear(2, pdim)       # Modo: pusher x, y
    encoder.eval().requires_grad_(False)
    info = {"repo_commit": _repo_commit(repo), "checkpoint": CKPT_URL if pretrained else None,
            "dim": int(encoder.embed_dim), "grid": IMG // 16}
    return encoder.to(device), predictor.to(device), info


def readout_net(dim: int, grid: int):
    """Token grid (B, grid*grid, dim) -> pose (B, 6): a 1x1 projection, two strided convs, a linear head."""
    from torch import nn

    class ReadOut(nn.Module):
        def __init__(self):
            super().__init__()
            self.grid = grid
            self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128))
            self.conv = nn.Sequential(nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU())
            self.head = nn.Linear(128, 6)

        def forward(self, tok):
            B = tok.shape[0]
            h = self.proj(tok.float()).transpose(1, 2).reshape(B, 128, self.grid, self.grid)
            return self.head(self.conv(h).mean((2, 3)))

    return ReadOut()


def unit_yaw(p: np.ndarray) -> np.ndarray:
    p = np.array(p, dtype=np.float32)
    n = np.linalg.norm(p[..., 4:6], axis=-1, keepdims=True)
    p[..., 4:6] = np.where(n > 1e-6, p[..., 4:6] / np.maximum(n, 1e-6), np.array([1.0, 0.0], np.float32))
    return p


# --- token cache ----------------------------------------------------------------------------------------------------

def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[Path]:
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    return paths


def chunk_episode(rgb, state, action, frameskip: int):
    """Model steps of one episode: frames at t = 0, k, 2k..., the mean action over each next k steps, the pusher
    position (state) and the 6-D pose at each kept frame."""
    n = min(len(rgb) - 1, len(action)) // frameskip
    idx = np.arange(n + 1) * frameskip
    acts = np.asarray(action[: n * frameskip], np.float32).reshape(n, frameskip, 2).mean(1)
    poses = unit_yaw(np.asarray(state, np.float32)[idx][:, POSE_IDX])
    return np.asarray(rgb)[idx], acts, poses[:, :2].copy(), poses


def encode_episodes(encoder, data: str | Path, cache: str | Path, frameskip: int = 5, max_episodes: int | None = None,
                    batch: int = 16, device: str = "cpu", log=print) -> int:
    """Encode every kept frame once and save ``cache/episode_*.pt`` (tokens in float16, actions, states, poses).

    Resumable: episodes already in the cache are skipped. Returns the number of episodes in the cache.
    """
    import torch

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    paths = load_episodes(data, max_episodes)
    for i, p in enumerate(paths):
        dst = cache / f"episode_{i:06d}.pt"
        if dst.exists():
            continue
        with np.load(p) as z:
            frames, acts, states, poses = chunk_episode(z["rgb"], z["state"], z["action"], frameskip)
        toks = []
        with torch.no_grad():
            for j in range(0, len(frames), batch):
                x = to_tubelets(frames[j:j + batch]).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                    toks.append(encoder(x).half().cpu())
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save({"tokens": torch.cat(toks), "actions": torch.as_tensor(acts), "states": torch.as_tensor(states),
                    "poses": torch.as_tensor(poses), "frameskip": frameskip}, tmp)
        os.replace(tmp, dst)
        if (i + 1) % 10 == 0:
            log(f"encoded {i + 1}/{len(paths)} episodes")
    return len(list(cache.glob("episode_*.pt")))


def load_cache(cache: str | Path) -> list[dict]:
    import torch

    out = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(Path(cache).glob("episode_*.pt"))]
    if not out:
        raise FileNotFoundError(f"no encoded episodes under {cache}; run the encode step first")
    return out


def sample_windows(eps: list[dict], rng: np.random.Generator, batch: int, steps: int):
    """``batch`` windows of ``steps + 1`` model steps: tokens (B, S+1, N, D), actions and states (B, S, 2), poses."""
    import torch

    ok = [i for i, e in enumerate(eps) if len(e["tokens"]) >= steps + 1]
    if not ok:
        raise ValueError(f"no encoded episode has {steps + 1} model steps")
    tok, act, st, po = [], [], [], []
    for _ in range(batch):
        e = eps[ok[rng.integers(len(ok))]]
        t = int(rng.integers(0, len(e["tokens"]) - steps))
        tok.append(e["tokens"][t:t + steps + 1])
        act.append(e["actions"][t:t + steps])
        st.append(e["states"][t:t + steps])
        po.append(e["poses"][t:t + steps + 1])
    return torch.stack(tok), torch.stack(act), torch.stack(st), torch.stack(po)


# --- fine-tuning ----------------------------------------------------------------------------------------------------

def predict_next(predictor, tokens, actions, states):
    """Next-step tokens (B, N, D) from a token history (B, T, N, D) and T actions and states."""
    B, T, N, D = tokens.shape
    out = predictor(tokens.reshape(B, T * N, D), actions, states)
    return out[:, -N:]


def losses(predictor, readout, tokens, actions, states, poses, rollout: int):
    """Teacher-forcing and rollout L1 losses on token windows (as in V-JEPA 2-AC), plus the read-out MSE."""
    import torch

    B, S1, N, D = tokens.shape
    S = S1 - 1
    z = tokens.float()
    tf = predictor(z[:, :S].reshape(B, S * N, D), actions, states).reshape(B, S, N, D)
    l_tf = (tf - z[:, 1:]).abs().mean()
    hist = z[:, :1]
    l_ro = torch.zeros((), device=z.device)
    for t in range(min(rollout, S)):
        nxt = predict_next(predictor, hist, actions[:, :t + 1], states[:, :t + 1])
        l_ro = l_ro + (nxt - z[:, t + 1]).abs().mean()
        hist = torch.cat([hist, nxt[:, None]], 1)
    l_ro = l_ro / max(1, min(rollout, S))
    l_pose = ((readout(z.reshape(B * S1, N, D)) - poses.reshape(B * S1, 6).float()) ** 2).sum(-1).mean()
    return l_tf, l_ro, l_pose


def _save_atomic(obj, path: Path) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(cache: str | Path, out: str | Path, predictor, info: dict, steps: int = 20000, batch: int = 4,
          save_every: int = 250, seed: int = 0, device: str = "cpu", max_minutes: float | None = None,
          log=print, **overrides) -> dict:
    """Fine-tune ``predictor`` and train the read-out on cached tokens; resume from ``out/last.pt``.

    The bundle holds the predictor, the read-out, the config and the optimiser and random-number states, so a
    stopped and resumed run matches one straight run. Stops after saving once ``max_minutes`` have passed.
    """
    import torch

    cfg = {**DEFAULTS, **overrides, **info}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    eps = load_cache(cache)
    cfg["frameskip"] = int(eps[0]["frameskip"])
    dim, grid = int(eps[0]["tokens"].shape[-1]), int(math.isqrt(eps[0]["tokens"].shape[-2]))
    cfg.update(dim=dim, grid=grid)
    readout = readout_net(dim, grid).to(device)
    predictor = predictor.to(device).train()
    new = [p for n, p in predictor.named_parameters() if n.startswith(("action_encoder", "state_encoder"))]
    old = [p for n, p in predictor.named_parameters() if not n.startswith(("action_encoder", "state_encoder"))]
    opt = torch.optim.AdamW([{"params": old, "lr": cfg["lr"]},
                             {"params": new + list(readout.parameters()), "lr": cfg["new_lr"]}], weight_decay=0.04)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step = 0
    if last.exists():
        from modo_sim.checkpoints import trusted_resume_load

        st = trusted_resume_load(last, map_location=device)  # this run's own resume file
        predictor.load_state_dict(st["predictor"])
        readout.load_state_dict(st["readout"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step = int(st["step"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"resumed from step {step}")
    t0 = time.time()

    def ckpt():
        return {"config": cfg, "predictor": predictor.state_dict(), "readout": readout.state_dict(),
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}

    while step < steps:
        tok, act, sta, po = (x.to(device) for x in sample_windows(eps, rng, batch, cfg["history"]))
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            l_tf, l_ro, l_pose = losses(predictor, readout, tok, act, sta, po, cfg["rollout"])
            loss = l_tf + l_ro + 10.0 * l_pose
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(predictor.parameters()) + list(readout.parameters()), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % max(1, save_every) == 0 or step == steps:
            _save_atomic(ckpt(), last)
            log(f"step {step}/{steps} tf {float(l_tf):.4f} rollout {float(l_ro):.4f} pose {float(l_pose):.5f}")
            if max_minutes is not None and (time.time() - t0) / 60 > max_minutes and step < steps:
                log("time limit reached; rerun to continue")
                break
    return ckpt()


# --- benchmark adapter ----------------------------------------------------------------------------------------------

class Backend:
    """encode / predict / readout around an encoder, a fine-tuned predictor and a read-out."""

    def __init__(self, encoder, predictor, readout, cfg: dict, device: str = "cpu") -> None:
        self.encoder, self.predictor, self.ro = encoder.eval(), predictor.eval(), readout.eval()
        self.frameskip, self.history = int(cfg["frameskip"]), int(cfg["history"])
        self.device = device

    def encode(self, frames):
        import torch

        with torch.no_grad():
            tok = self.encoder(to_tubelets(frames).to(self.device)).float()
        return {"tokens": tok[None, -1:], "actions": [], "states": []}

    def predict(self, st, action, state):
        import torch

        acts = (st["actions"] + [np.asarray(action, np.float32)])[-self.history:]
        sts = (st["states"] + [np.asarray(state, np.float32)])[-self.history:]
        hist = st["tokens"][:, -len(acts):]
        with torch.no_grad():
            a = torch.as_tensor(np.stack(acts))[None].to(self.device)
            s = torch.as_tensor(np.stack(sts))[None].to(self.device)
            nxt = predict_next(self.predictor, hist, a, s).float()
        return {"tokens": torch.cat([st["tokens"], nxt[:, None]], 1)[:, -self.history:], "actions": acts,
                "states": sts}

    def readout(self, st) -> np.ndarray:
        import torch

        with torch.no_grad():
            return unit_yaw(self.ro(st["tokens"][0, -1:]).cpu().numpy())[0]


class VJepa2AC(WorldModelAPI):
    """Modo's world-model interface on a fine-tuned V-JEPA 2-AC bundle (or any backend with the same methods)."""

    name = "vjepa2-ac (fine-tuned on Modo Push-T)"
    context = 1

    def __init__(self, backend=None) -> None:
        self._backend = backend

    @property
    def backend(self):
        if self._backend is None:
            import torch

            repo, bundle = os.environ.get("MODO_VJEPA2_REPO"), os.environ.get("MODO_VJEPA2AC_BUNDLE")
            if not repo:
                raise RuntimeError("set MODO_VJEPA2_REPO to a clone of https://github.com/facebookresearch/vjepa2")
            if not bundle or not Path(bundle).exists():
                raise RuntimeError("set MODO_VJEPA2AC_BUNDLE to a bundle made by `vjepa2ac_modo.py train`")
            from modo_sim.checkpoints import load_checkpoint

            device = "cuda" if torch.cuda.is_available() else "cpu"
            b = load_checkpoint(bundle, map_location="cpu")
            enc, pred, _ = load_vjepa2_ac(repo, device)
            pred.load_state_dict(b["predictor"])
            ro = readout_net(b["config"]["dim"], b["config"]["grid"])
            ro.load_state_dict(b["readout"])
            self._backend = Backend(enc, pred, ro.to(device), b["config"], device)
        return self._backend

    def reset(self, frames, actions, states=None):
        self.state = self.backend.encode(np.asarray(frames)[-1:])
        self.pose = np.asarray(self.backend.readout(self.state), np.float64)
        self.pending: list[np.ndarray] = []
        self.chunk_start = self.pose[:2].copy()
        return np.repeat(self.pose[None].astype(np.float32), len(frames), 0)

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        self.pending.append(a)
        lim = HALF - 0.01
        self.pose[:2] = np.clip(self.pose[:2] + a * MODO_ACTION_M, -lim, lim)
        if len(self.pending) == self.backend.frameskip:
            self.state = self.backend.predict(self.state, np.mean(self.pending, 0), self.chunk_start)
            self.pose[2:] = np.asarray(self.backend.readout(self.state), np.float64)[2:]
            self.pending = []
            self.chunk_start = self.pose[:2].copy()
        return self.pose.astype(np.float32)

    # Episodes share one backend (the model weights) instead of the base class's deep copy per episode.
    def reset_batch(self, frames, actions, states=None):
        self._episodes = [type(self)(self.backend) for _ in range(len(frames))]
        return np.stack([m.reset(f, a) for m, f, a in zip(self._episodes, frames, actions)])

    def step_batch(self, actions):
        return np.stack([m.step(a) for m, a in zip(self._episodes, actions)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="encode Modo frames with the frozen V-JEPA 2 encoder (resumable)")
    e.add_argument("--data", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--frameskip", type=int, default=DEFAULTS["frameskip"])
    e.add_argument("--max-episodes", type=int, default=100)
    t = sub.add_parser("train", help="fine-tune the predictor and train the read-out (resumable)")
    t.add_argument("--cache", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--save-every", type=int, default=250)
    t.add_argument("--max-minutes", type=float, default=None)
    for q in (e, t):
        q.add_argument("--repo", default=os.environ.get("MODO_VJEPA2_REPO"), help="vjepa2 clone (MODO_VJEPA2_REPO)")
        q.add_argument("--device", default=None)
    a = p.parse_args(argv)
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not a.repo:
        p.error("--repo or MODO_VJEPA2_REPO is required")
    enc, pred, info = load_vjepa2_ac(a.repo, device)
    if a.cmd == "encode":
        encode_episodes(enc, a.data, a.cache, a.frameskip, a.max_episodes, device=device)
    else:
        del enc
        train(a.cache, a.out, pred, info, a.steps, a.batch, a.save_every, device=device, max_minutes=a.max_minutes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
