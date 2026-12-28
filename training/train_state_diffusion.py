# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the small state diffusion world model (``modo_sim/neural/state_diffusion.py``) on Modo episodes.

    python training/train_state_diffusion.py --data data/pusht_random --out runs/state_diffusion --steps 20000

The run saves ``<out>/last.pt`` every ``--save-every`` steps; running the same command again resumes from it.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.neural.state_diffusion import DiffusionConfig, train  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="folder of chunk_*/episode_*.npz from training/generate_dataset.py")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="training seed")
    p.add_argument("--save-every", type=int, default=1000)
    for f in fields(DiffusionConfig):
        name = "sample-seed" if f.name == "seed" else f.name.replace("_", "-")
        p.add_argument("--" + name, dest="cfg_" + f.name, type=type(f.default), default=f.default)
    a = p.parse_args(argv)
    cfg = DiffusionConfig(**{f.name: getattr(a, "cfg_" + f.name) for f in fields(DiffusionConfig)})
    train(a.data, a.out, cfg, steps=a.steps, batch=a.batch, lr=a.lr, max_episodes=a.max_episodes, seed=a.seed,
          save_every=a.save_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
