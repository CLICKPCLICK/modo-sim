# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the PETS-style state ensemble (``modo_sim.neural.ensemble_dynamics``) on Modo episodes.

    python training/train_ensemble_dynamics.py --data data/pusht_random --out runs/ensemble/ensemble.pt
"""

from __future__ import annotations

import argparse

from modo_sim.neural.ensemble_dynamics import train


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=0,
                   help="also keep a checkpoint every N steps as <out stem>_step<N>.pt (checkpoint selection, #456)")
    a = p.parse_args(argv)
    train(a.data, a.out, a.members, a.steps, a.batch, max_episodes=a.max_episodes, seed=a.seed,
          save_every=a.save_every)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
