# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train the TriFinger push state world model (``modo_sim.real.trifinger_dynamics``) and evaluate it on held-out episodes.

    python training/train_trifinger_dynamics.py --records records/trifinger_push_real_expert --out runs/tf_wm

``--records`` is a record set of ``modo_sim.real`` (for example written from a TriFinger push dataset with
``modo_sim.real.trifinger.load_zarr``). Running the same command again after an interruption continues from
``OUT/resume.pt``. Writes ``OUT/model.pt``, ``OUT/history.json`` (losses and the episode split) and
``OUT/eval.json`` (cube position error after 1, 10 and 50 steps on the validation episodes, in cm).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modo_sim.real import read_episodes
from modo_sim.real.trifinger_dynamics import MODEL_FILE, Config, TriFingerDynamics, evaluate, split_episodes, train


def main(argv: list[str] | None = None) -> int:
    d = Config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-episodes", type=int, default=None, help="use only the first N episodes (a quick subset)")
    p.add_argument("--members", type=int, default=d.members)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--blocks", type=int, default=d.blocks)
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--batch", type=int, default=d.batch)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--val-fraction", type=float, default=d.val_fraction)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--save-every", type=int, default=d.save_every)
    p.add_argument("--stride", type=int, default=50, help="steps between evaluation start points")
    a = p.parse_args(argv)
    cfg = Config(members=a.members, hidden=a.hidden, blocks=a.blocks, steps=a.steps, batch=a.batch, lr=a.lr,
                 val_fraction=a.val_fraction, seed=a.seed, save_every=a.save_every)
    episodes = read_episodes(a.records)[:a.max_episodes]
    info = train(episodes, a.out, cfg)
    _, val = split_episodes(episodes, cfg.val_fraction, cfg.seed)
    res = evaluate(TriFingerDynamics.load(a.out / MODEL_FILE), val, stride=a.stride)
    res.update({"records": str(a.records), "config": vars(a) | {"records": str(a.records), "out": str(a.out)},
                "train_episodes": len(info["train_episodes"]), "val_episodes": len(info["val_episodes"])})
    (a.out / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k.startswith("H")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
