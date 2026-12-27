# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Fit the ridge or k-NN state dynamics (``modo_sim.neural.simple_dynamics``) on Modo episodes, numpy only.

    python training/train_simple_dynamics.py --model ridge --features block --data data/pusht_random \\
        --out runs/simple/ridge_block.npz
    python training/train_simple_dynamics.py --model knn --features block --k 8 --data data/pusht_random \\
        --out runs/simple/knn_block.npz

The last ``--val-fraction`` of the episodes (in file order) is held out and the one-step error on it is printed
and written next to the checkpoint as ``<out>.json``; the checkpoint itself is fitted on the other episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.neural import simple_dynamics as sd  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=sd.MODELS, required=True)
    p.add_argument("--features", choices=sd.FEATURES, default="block")
    p.add_argument("--data", required=True, help="folder of chunk_*/episode_*.npz from training/generate_dataset.py")
    p.add_argument("--out", required=True, help="checkpoint path (.npz)")
    p.add_argument("--alpha", type=float, default=1e-3, help="ridge: regularisation on standardised inputs")
    p.add_argument("--k", type=int, default=8, help="knn: number of neighbours")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--max-transitions", type=int, default=None,
                   help="random subset of the training transitions (knn stores all it is given)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if not 0 <= a.val_fraction < 1:
        p.error("--val-fraction must be in [0, 1)")

    t0 = time.time()
    episodes = sd.load_episodes(a.data, a.max_episodes)
    n_val = int(round(len(episodes) * a.val_fraction)) if len(episodes) > 1 else 0
    train, val = episodes[:len(episodes) - n_val], episodes[len(episodes) - n_val:]
    X, Y = sd.transitions(train, a.features)
    params = sd.fit(X, Y, a.model, a.features, alpha=a.alpha, k=a.k, max_transitions=a.max_transitions,
                    seed=a.seed)
    sd.save(params, a.out)
    report = {"model": a.model, "features": a.features, "alpha": a.alpha if a.model == "ridge" else None,
              "k": a.k if a.model == "knn" else None, "data": str(a.data), "train_episodes": len(train),
              "val_episodes": len(val), "train_transitions": int(params["n_transitions"]),
              "train_one_step": sd.one_step_error(params, train),
              "val_one_step": sd.one_step_error(params, val) if val else None,
              "seconds": round(time.time() - t0, 1)}
    Path(str(a.out) + ".json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
