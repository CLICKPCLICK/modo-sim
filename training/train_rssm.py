# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the small RSSM baseline world model (``modo_sim/neural/rssm.py``) on a Modo ``rgb_state`` dataset.

    python training/train_rssm.py --data datasets/pusht_random --out runs/rssm --steps 20000

The run saves ``<out>/last.pt`` every ``--save-every`` steps; running the same command again resumes from it.
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from modo_sim.neural.rssm import RSSMConfig, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="Folder with chunk_*/episode_*.npz (rgb, state, action).")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=32, help="Frames per training sequence.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--save-every", type=int, default=500)
    for f in fields(RSSMConfig):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = p.parse_args()
    cfg = RSSMConfig(**{f.name: getattr(a, f.name) for f in fields(RSSMConfig)})
    train(a.data, a.out, cfg, steps=a.steps, batch=a.batch, length=a.length, lr=a.lr, max_episodes=a.max_episodes,
          seed=a.seed, device=a.device, save_every=a.save_every)


if __name__ == "__main__":
    main()
