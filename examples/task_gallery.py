# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Render the reset frame of every registered Modo task to a PNG, for the docs' task gallery.

    MUJOCO_GL=egl python examples/task_gallery.py --out docs/assets/tasks

Runs headless (set ``MUJOCO_GL=egl`` or ``osmesa`` on Linux). One ``<task id>.png`` per task, from the
environment's own ``render()`` at reset seed 0, saved as an optimised palette PNG so each image stays small.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import modo_sim  # noqa: F401  # registers the Modo tasks


def task_ids() -> list[str]:
    """Every Modo task registered by ``import modo_sim``, in registration order.

    Read in a fresh Python process, so tasks registered on the fly by other code in this process (the
    shifted-physics or mesh variants of ``modo_sim.bench``, test fixtures) are not included.
    """
    code = "import gymnasium as gym, modo_sim; print('\\n'.join(k for k in gym.registry if k.startswith('Modo')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def render_task(env_id: str, seed: int = 0) -> np.ndarray:
    """The ``(H, W, 3)`` RGB frame of ``env_id`` right after ``reset(seed=seed)``."""
    env = gym.make(env_id, render_mode="rgb_array")
    try:
        env.reset(seed=seed)
        frame = env.render()
    finally:
        env.close()
    if frame is None:
        raise RuntimeError(f"{env_id}: render() returned no frame")
    return np.asarray(frame)[..., :3]


def save_png(frame: np.ndarray, path: Path, size: int = 256) -> Path:
    img = Image.fromarray(frame.astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
    img.quantize(colors=128).save(path, optimize=True)
    return path


def main(argv: list[str] | None = None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("docs/assets/tasks"))
    p.add_argument("--size", type=int, default=256, help="Side of the square PNG in pixels.")
    p.add_argument("--tasks", nargs="*", default=None, help="Task ids (default: every registered Modo task).")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    written = []
    for env_id in a.tasks or task_ids():
        written.append(save_png(render_task(env_id), a.out / f"{env_id}.png", a.size))
        print(written[-1], f"{written[-1].stat().st_size // 1024} KB")
    return written


if __name__ == "__main__":
    main()
