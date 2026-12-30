# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the small latent JEPA-style world model (``modo_sim.neural.latent_jepa``) on a CPU; resumable.

    python training/train_latent_jepa.py --data data/pusht_random --out runs/latent_jepa --steps 20000
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.neural import latent_jepa as lj  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--rollout", type=int, default=4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cfg = lj.JEPAConfig(latent=a.latent, width=a.width, rollout=a.rollout)
    path = lj.train(a.data, a.out, steps=a.steps, batch=a.batch, lr=a.lr, save_every=a.save_every, seed=a.seed,
                    cfg=cfg, max_episodes=a.max_episodes, max_minutes=a.max_minutes)
    print("stopped; rerun to continue" if path is None else f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
