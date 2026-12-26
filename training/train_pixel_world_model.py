# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the pixel-space world model (modo_sim.neural.pixel_world_model) on Modo episodes with frames.

    python training/train_pixel_world_model.py --data data/pusht_random --out runs/pixel_wm --steps 30000

Rerunning the same command resumes from ``<out>/train_state.pt``. ``--max-minutes`` stops after saving, for time
limits (Kaggle); the next run continues.
"""

from __future__ import annotations

import argparse
import sys

from modo_sim.neural.pixel_world_model import PixelConfig, train


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.device is None:
        import torch

        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    path = train(a.data, a.out, a.steps, a.batch, a.lr, a.save_every, a.seed, a.device, PixelConfig(width=a.width),
                 a.max_episodes, a.max_minutes)
    print("model:", path if path else "not finished (rerun to continue)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
