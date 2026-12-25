# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Run Meta's DINO-WM and JEPA-WM Push-T world models on Modo's benchmark through ``load_world_model``.

One command scores either model on a Modo track under Protocol 1.0 (the default of ``modo-eval``)::

    git clone https://github.com/facebookresearch/jepa-wms
    pip install einops timm tensordict omegaconf "ruamel.yaml" clusterscope
    export MODO_JEPA_WMS_REPO=$PWD/jepa-wms
    python -m modo_sim.cli --world-model benchmarks.external.jepa_wms_modo:DinoWM --track mixed --workers 1
    python -m modo_sim.cli --world-model benchmarks.external.jepa_wms_modo:JepaWM --track mixed --workers 1

(``python -m modo_sim.cli`` is ``modo-eval``; run it from the repository root so that ``benchmarks`` is
importable). On first use each model downloads its
weights (Hugging Face ``facebook/jepa-wms``, else ``dl.fbaipublicfiles.com``) through the repository's own
``hubconf.py``, and a pose read-out for Modo frames is trained once and cached (see ``train_readout``).

What the adapter does, step by step:

* **Frames.** Modo gives 128 x 128 overhead images; the models were trained on 224 x 224 renders of the pymunk
  Push-T task. Frames are resized to 224 (bilinear) and encoded by the model's own encoder.
* **Read-out.** The release has no state read-out for Modo, so a small conv net (the same architecture as
  ``jepa_wms_pusht.py``) maps the model's 16 x 16 DINOv2 patch grid of a *Modo* frame to Modo's 6-D pose
  (pusher x, y, block x, y in metres, block yaw cosine and sine). It is trained on encoded Modo frames of
  random states from training start states and cached in ``$MODO_CACHE/external`` (default
  ``~/.cache/modo-sim/external``).
* **Space.** Both tasks are seen from above over a square workspace: Modo's spans +-0.315 m, the pymunk window
  512 px, with x to the right and image y downwards (Modo's +y is up in its images). So
  ``px = (x + 0.315) / 0.63 * 512`` and ``py = (0.315 - y) / 0.63 * 512`` (``modo_to_px``).
* **Time.** One model step is ``FS = 5`` pymunk control steps of 0.1 s, that is 0.5 s or ``CHUNK = 25`` Modo
  steps of 20 ms. The adapter collects 25 Modo delta actions, converts their summed pusher displacement to
  pixels and splits it into 5 equal relative pymunk actions (units of 100 px), and steps the model once. In
  between, the pusher is dead-reckoned from the commanded moves and the block keeps the last predicted pose.
* **Proprio.** The models also take the agent's position (pixels) and velocity; the position is the read-out
  pusher position of the context frame and the velocity zero. Later steps feed only actions to the model.

Environment differences that the adapter cannot remove, so the scores measure transfer, not the models'
in-domain quality: Modo's T has different proportions, colours, lighting and goal marker than the pymunk T;
Modo's physics (MuJoCo, friction, a pusher that follows a position target at up to 2 cm per step) differs from
pymunk's PD-driven agent; and decisions inside a chunk are made on dead-reckoned, not predicted, block poses.

Licence: jepa-wms code and weights are CC BY-NC 4.0 (non-commercial) and DINOv2 is Apache-2.0; both are
downloaded from their own sources at run time and nothing from them is copied into Modo.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI

FS = 5                 # pymunk control steps per world-model step
CHUNK = 25             # Modo 20 ms steps per world-model step (FS x 0.1 s)
HALF = 0.315           # Modo workspace half-width (m)
WINDOW = 512.0         # pymunk window size (px)
PX_PER_M = WINDOW / (2 * HALF)
PYMUNK_ACTION_PX = 100.0   # a pymunk relative action of 1.0 moves the target 100 px
MODO_ACTION_M = 0.02       # a Modo delta action of 1.0 moves the target 2 cm


def modo_to_px(xy: np.ndarray) -> np.ndarray:
    """Modo workspace coordinates (m, y up) -> pymunk window pixels (y down)."""
    xy = np.asarray(xy, np.float64)
    return np.stack([(xy[..., 0] + HALF) * PX_PER_M, (HALF - xy[..., 1]) * PX_PER_M], -1)


def chunk_to_pymunk(deltas: np.ndarray) -> np.ndarray:
    """``CHUNK`` Modo delta actions (CHUNK, 2) -> ``FS`` pymunk relative actions (FS, 2) with the same displacement."""
    move_m = np.asarray(deltas, np.float64).sum(0) * MODO_ACTION_M
    move_px = np.array([move_m[0], -move_m[1]]) * PX_PER_M
    return np.repeat((move_px / FS / PYMUNK_ACTION_PX)[None], FS, 0).astype(np.float32)


def proprio(pusher_xy: np.ndarray) -> np.ndarray:
    """The models' proprio input (N, 4): agent position in pixels and velocity (zero: Modo gives no velocity)."""
    px = modo_to_px(np.asarray(pusher_xy, np.float64).reshape(-1, 2))
    return np.concatenate([px, np.zeros_like(px)], -1).astype(np.float32)


def resize_frames(frames: np.ndarray, size: int = 224) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, size, size, 3) uint8, bilinear."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


class LatentWMAdapter(WorldModelAPI):
    """Modo's world-model interface on top of a latent world model with a pose read-out.

    ``backend`` provides ``encode(frames224, proprio_px) -> state``, ``predict(state, pymunk_actions) -> state``
    and ``readout(state) -> (6,)`` Modo pose. It is built lazily by ``make_backend`` so that importing this module
    costs nothing.
    """

    name = "latent_wm"
    context = 1

    def __init__(self, backend=None) -> None:
        self._backend = backend

    @property
    def backend(self):
        if self._backend is None:
            self._backend = self.make_backend()
        return self._backend

    def make_backend(self):
        raise NotImplementedError

    def reset(self, frames, actions, states=None):
        frames = np.asarray(frames)
        b = self.backend
        big = resize_frames(frames)
        first = b.readout(b.encode(big, proprio(np.zeros((len(frames), 2)))))   # pusher position for proprio
        self.state = b.encode(big, proprio(first[..., :2]))
        pose = np.asarray(b.readout(self.state), np.float64)
        self.pose = pose[-1].copy()
        self.pending: list[np.ndarray] = []
        return pose

    # Batched interface without the base class's deep copies: episodes share one backend (the model weights).
    def reset_batch(self, frames, actions, states=None):
        self._episodes = [type(self)(self.backend) for _ in range(len(frames))]
        return np.stack([m.reset(f, a) for m, f, a in zip(self._episodes, frames, actions)])

    def step_batch(self, actions):
        return np.stack([m.step(a) for m, a in zip(self._episodes, actions)])

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        self.pending.append(a)
        lim = HALF - 0.01
        self.pose[:2] = np.clip(self.pose[:2] + a * MODO_ACTION_M, -lim, lim)   # dead-reckoned pusher
        if len(self.pending) == CHUNK:
            self.state = self.backend.predict(self.state, chunk_to_pymunk(np.stack(self.pending)))
            pred = np.asarray(self.backend.readout(self.state), np.float64)[-1]
            self.pose[2:] = pred[2:]
            self.pending = []
        return self.pose.copy()


# ------------------------------------------------------------------------------------------ jepa-wms backend
def cache_dir() -> Path:
    return Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim")) / "external"


class JepaWMsBackend:
    """encode / predict / readout for a jepa-wms Push-T model, reusing ``jepa_wms_pusht.py``."""

    def __init__(self, repo: str, model_name: str, readout_path: Path) -> None:
        import torch

        from benchmarks.external import jepa_wms_pusht as jw

        self.jw = jw
        self.model, self.pre = jw.load_model(repo, model_name)
        self.ro = jw.readout_net()
        self.ro.load_state_dict(torch.load(readout_path, map_location="cpu"))
        self.ro.eval()

    def encode(self, frames224, proprio_px):
        return self.jw.Imagination(self.model, self.pre, frames224, proprio_px)

    def predict(self, im, pymunk_actions):
        im.step(np.asarray(pymunk_actions)[None])
        return im

    def readout(self, im):
        import torch

        with torch.no_grad():
            return self.ro(im.vid[:, -1]).numpy()


class _JepaWMs(LatentWMAdapter):
    model_name = ""

    def make_backend(self):
        repo = os.environ.get("MODO_JEPA_WMS_REPO")
        if not repo or not Path(repo, "hubconf.py").exists():
            raise RuntimeError("set MODO_JEPA_WMS_REPO to a clone of https://github.com/facebookresearch/jepa-wms")
        path = cache_dir() / f"{self.model_name}_modo_readout.pt"
        if not path.exists():
            train_readout(repo, self.model_name, path)
        return JepaWMsBackend(repo, self.model_name, path)


class DinoWM(_JepaWMs):
    """DINO-WM trained on pymunk Push-T (``dino_wm_pusht`` in facebookresearch/jepa-wms)."""

    name = "dino_wm_pusht (modo adapter)"
    model_name = "dino_wm_pusht"


class JepaWM(_JepaWMs):
    """JEPA-WM trained on pymunk Push-T (``jepa_wm_pusht`` in facebookresearch/jepa-wms)."""

    name = "jepa_wm_pusht (modo adapter)"
    model_name = "jepa_wm_pusht"


# ------------------------------------------------------------------------------------------ read-out for Modo
def modo_readout_data(episodes: int, length: int, first_seed: int = 0, seed: int = 0):
    """Frames (N, 128, 128, 3) and Modo poses (N, 6) of random play from training start states."""
    import gymnasium as gym

    import modo_sim  # noqa: F401

    rng = np.random.default_rng(seed)
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state", action_mode="delta").unwrapped
    frames, poses = [], []
    for e in range(episodes):
        obs, _ = env.reset(seed=first_seed + e)
        for t in range(length):
            s = obs["state"]
            frames.append(obs["rgb"])
            poses.append([s[0], s[1], s[4], s[5], s[6], s[7]])
            if rng.random() < 0.5:   # head for the block half the time, so pushes are in the data
                a = np.clip((s[4:6] - s[0:2]) / MODO_ACTION_M + rng.normal(0, 0.3, 2), -1, 1)
            else:
                a = rng.uniform(-1, 1, 2)
            obs, *_ = env.step(a.astype(np.float32))
    env.close()
    return np.stack(frames), np.asarray(poses, np.float32)


def fit_readout(latents, poses, epochs: int = 30, seed: int = 0):
    """Train the patch-grid read-out on (latent, Modo pose) pairs; returns the net."""
    import torch

    from benchmarks.external import jepa_wms_pusht as jw

    torch.manual_seed(seed)
    ro = jw.readout_net()
    y = torch.as_tensor(poses)
    opt = torch.optim.AdamW(ro.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 128):
            idx = perm[i:i + 128]
            loss = ((ro(latents[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ro.eval()


def train_readout(repo: str, model_name: str, out: Path, episodes: int = 60, length: int = 40) -> None:
    """Encode Modo frames with the model and fit the read-out to Modo poses (once per model, then cached)."""
    import torch

    from benchmarks.external import jepa_wms_pusht as jw

    print(f"  training a Modo read-out for {model_name} (once; cached in {out})", flush=True)
    model, _ = jw.load_model(repo, model_name)
    frames, poses = modo_readout_data(episodes, length)
    big = resize_frames(frames)
    z = jw.encode_frames(model, big, proprio(poses[:, :2]))
    ro = fit_readout(z, poses)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ro.state_dict(), out)
