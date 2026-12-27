# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Released TriFinger push policies (TorchScript checkpoints) as Modo policies, and a pool of them by training step.

The training checkpoints of the expert TriFinger push and lift policies (Isaac Gym training; Gürtler, Edmond,
doi:10.17617/3.JA8ZW4, CC BY 4.0) are TorchScript files that map a batch of flat 97-D push observations (the
layout of ``modo_sim.real.trifinger.PUSH_LAYOUT``) to 9 joint torques. Checkpoints saved at different points of
training make a pool of policies of different skill. Following the reference policy of ``trifinger-rl-example``,
a policy is run on CPU in float32 with a batch of one and its torques are clipped to the robot's limit
(0.397 N m per joint, ``trifinger_simulation.trifingerpro_limits``).

    from modo_sim.real.trifinger_policy import build_pool, TriFingerTorchPolicy
    pool = build_pool("checkpoints/push")          # sorted by training step, with SHA-256 of each file
    policy = TriFingerTorchPolicy(pool[-1].path)
    torques = policy(observation)                  # (97,) -> (9,)

Loading needs ``torch.jit.load``, which PyTorch 2.15 marks as deprecated and 2.16 no longer has; with such a
version :func:`load_torchscript` raises an error that says so. Listing and hashing a pool needs no PyTorch.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from modo_sim.real.trifinger import ACTION_DIM, OBS_DIM

TORQUE_LIMIT_NM = 0.397
LICENCE = "CC BY 4.0"
CITATION = ("Gürtler, Training checkpoints for the TriFinger Cube Push and Lift tasks, Edmond, "
            "doi:10.17617/3.JA8ZW4; policies of Gürtler et al., Benchmarking Offline Reinforcement Learning on "
            "Real-Robot Hardware, ICLR 2023")
CHECKPOINT_SUFFIXES = (".pt", ".pth")


def training_step(path: str | Path) -> int | None:
    """Training step written in a checkpoint's file name: the last group of digits in its stem (``None`` if none).

    ``push_policy_120000.pt`` -> 120000, ``model-ep0450.pth`` -> 450, ``push.pt`` -> None.
    """
    digits = re.findall(r"\d+", Path(path).stem)
    return int(digits[-1]) if digits else None


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_torchscript(path: str | Path) -> Any:
    """``torch.jit.load(path)`` on CPU, with a clear error when this PyTorch can no longer read TorchScript."""
    import torch

    load = getattr(torch.jit, "load", None)
    if load is None:
        raise RuntimeError(f"PyTorch {torch.__version__} cannot load TorchScript checkpoints (torch.jit.load was "
                           "removed); install a version that has it, e.g. pip install 'torch<2.16'")
    return load(str(path), map_location=torch.device("cpu"))


class TriFingerTorchPolicy:
    """One released checkpoint as a policy: flat 97-D observation -> 9 joint torques (N m).

    ``loader`` replaces :func:`load_torchscript` (tests, or a converted model); it must return a callable that
    maps a float32 tensor of shape ``(batch, 97)`` to ``(batch, 9)``.
    """

    def __init__(self, path: str | Path, clip: bool = True,
                 loader: Callable[[str | Path], Any] | None = None) -> None:
        self.path = Path(path)
        self.name = self.path.stem
        self.step = training_step(self.path)
        self.sha256 = sha256_file(self.path)
        self.clip = clip
        self.model = (loader or load_torchscript)(self.path)

    def reset(self, seed: int | None = None) -> None:
        """The released policies keep no state between steps; kept for the interface of Modo's policies."""

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        """Torques for one observation ``(97,)`` -> ``(9,)`` or a batch ``(n, 97)`` -> ``(n, 9)``."""
        import torch

        obs = np.asarray(observation, np.float32)
        if obs.shape[-1] != OBS_DIM or obs.ndim not in (1, 2):
            raise ValueError(f"expected a ({OBS_DIM},) observation or a (n, {OBS_DIM}) batch, got {obs.shape}")
        single = obs.ndim == 1
        with torch.no_grad():
            out = self.model(torch.from_numpy(obs[None] if single else obs))
        act = np.asarray(out.detach().cpu().numpy(), np.float32)
        if act.shape != (1 if single else len(obs), ACTION_DIM):
            raise ValueError(f"{self.name}: model returned shape {act.shape}, expected (batch, {ACTION_DIM})")
        if self.clip:
            act = np.clip(act, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
        return act[0] if single else act


@dataclass(frozen=True)
class Checkpoint:
    """A checkpoint file of a pool: its path, training step (from the file name) and SHA-256."""

    path: Path
    step: int | None
    sha256: str

    @property
    def name(self) -> str:
        return self.path.stem

    def load(self, clip: bool = True, loader: Callable[[str | Path], Any] | None = None) -> TriFingerTorchPolicy:
        policy = TriFingerTorchPolicy(self.path, clip=clip, loader=loader)
        if policy.sha256 != self.sha256:
            raise ValueError(f"{self.path} changed since the pool was built")
        return policy


def build_pool(folder: str | Path, pattern: str = "*") -> list[Checkpoint]:
    """Checkpoints under ``folder`` (``.pt``/``.pth`` files matching ``pattern``, searched recursively), sorted
    by training step; files without a step in their name come last, by name. Raises if two files share a step.
    """
    folder = Path(folder)
    files = sorted(p for p in folder.rglob(pattern) if p.is_file() and p.suffix in CHECKPOINT_SUFFIXES)
    pool = [Checkpoint(p, training_step(p), sha256_file(p)) for p in files]
    steps = [c.step for c in pool if c.step is not None]
    dup = sorted({s for s in steps if steps.count(s) > 1})
    if dup:
        raise ValueError(f"several checkpoints share training steps {dup}; pass a narrower pattern")
    return sorted(pool, key=lambda c: (c.step is None, c.step if c.step is not None else 0, str(c.path)))


def pool_manifest(pool: list[Checkpoint], root: str | Path | None = None) -> list[dict]:
    """JSON-ready rows (name, file relative to ``root`` with ``/`` separators on every OS, step, SHA-256)."""
    base = Path(root) if root is not None else None
    return [{"name": c.name, "file": (c.path.relative_to(base) if base else c.path).as_posix(), "step": c.step,
             "sha256": c.sha256} for c in pool]
