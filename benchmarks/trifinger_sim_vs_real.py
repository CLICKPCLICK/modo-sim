# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sim-to-real gap of a TriFinger push world model (issue #461). [EXPERIMENTAL]

Trains the TriFinger push state world model (``modo_sim.real.trifinger_dynamics``) once on simulated and once on
real episodes, with the same architecture, settings and number of transitions, and tests both on the same held-out
real episodes:

    python benchmarks/trifinger_sim_vs_real.py train --source sim --sim-records records/trifinger_push_sim_expert \\
        --real-records records/trifinger_push_real_expert --out runs/tf_sim
    python benchmarks/trifinger_sim_vs_real.py train --source real --sim-records records/trifinger_push_sim_expert \\
        --real-records records/trifinger_push_real_expert --out runs/tf_real
    python benchmarks/trifinger_sim_vs_real.py compare runs/tf_sim/result.json runs/tf_real/result.json

- **Held-out real episodes**: a seeded share (``--heldout-fraction``, 20%) of the real record set, chosen the same way
  for both sources; a model trained on real data never sees them.
- **Same data budget**: both sources are cut to the same number of transitions, by default the smaller of what the
  sim records and the real training episodes hold (``--transitions`` sets it); whole episodes are taken in a seeded
  order and the last one is shortened to fit.
- **Evaluation** on the held-out real episodes: cube position (cm) and orientation (degrees) error of open-loop
  rollouts after 1, 10 and 50 steps, and outcome agreement: whether a whole-episode rollout with the logged torques
  ends within 2 cm of the goal, as the logged episode did.

``train`` writes ``OUT/model.pt`` and ``OUT/result.json`` (Fidelity-like: ``summary`` and per-episode ``episodes``);
an interrupted run continues from ``OUT/resume.pt``. ``compare`` prints both results side by side and the gap
(real-trained minus sim-trained) and writes it with ``--out``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.resume import write_json  # noqa: E402
from modo_sim.real import RealEpisode, read_episodes, read_index  # noqa: E402
from modo_sim.real import trifinger_dynamics as td  # noqa: E402

TRACK = "trifinger-sim-vs-real"


def heldout_split(real: Sequence[RealEpisode], fraction: float, seed: int
                  ) -> tuple[list[RealEpisode], list[RealEpisode]]:
    """``(training pool, held-out)`` of the real episodes: a seeded share, by episode id so the order of the record
    set does not matter."""
    ids = sorted(e.episode_id for e in real)
    rng = np.random.default_rng(seed)
    n = max(1, int(round(fraction * len(ids))))
    held = set(rng.permutation(ids)[:n].tolist())
    return [e for e in real if e.episode_id not in held], [e for e in real if e.episode_id in held]


def n_transitions(episodes: Sequence[RealEpisode]) -> int:
    return sum(max(0, len(e.observations["obs"]) - 1) for e in episodes)


def take_transitions(episodes: Sequence[RealEpisode], n: int, seed: int) -> list[RealEpisode]:
    """Whole episodes in a seeded order until ``n`` transitions; the last is shortened to give exactly ``n``."""
    order = np.random.default_rng(seed).permutation(len(episodes))
    out, total = [], 0
    for i in order:
        e = episodes[int(i)]
        have = len(e.observations["obs"]) - 1
        if have < 1:
            continue
        need = n - total
        if have > need:
            if need < 1:
                break
            e = replace(e, actions=e.actions[:need + 1],
                        observations={k: v[:need + 1] for k, v in e.observations.items()})
            have = need
        out.append(e)
        total += have
        if total >= n:
            break
    if total < n:
        raise ValueError(f"only {total} transitions available, {n} asked for")
    return out


def _records_id(folder: Path) -> str:
    return hashlib.sha256(json.dumps(read_index(folder)["episodes"], sort_keys=True).encode()).hexdigest()


def train_and_evaluate(source: str, sim: Sequence[RealEpisode], real: Sequence[RealEpisode], out: Path,
                       cfg: td.Config, heldout_fraction: float = 0.2, transitions: int | None = None,
                       split_seed: int = 0, stride: int = 50, log=print) -> dict[str, Any]:
    """Train on ``source`` ("sim" or "real") and evaluate on the held-out real episodes; returns the result."""
    if source not in ("sim", "real"):
        raise ValueError(f"source must be 'sim' or 'real', got {source!r}")
    pool, held = heldout_split(real, heldout_fraction, split_seed)
    budget = min(n_transitions(sim), n_transitions(pool)) if transitions is None else int(transitions)
    train_eps = take_transitions(sim if source == "sim" else pool, budget, split_seed)
    info = td.train(train_eps, out, cfg, log=log)
    if not info["done"]:
        raise RuntimeError("training stopped before the end; run the same command again to continue")
    model = td.TriFingerDynamics.load(Path(out) / td.MODEL_FILE)
    errors = td.evaluate(model, held, stride=stride)
    outcome = td.outcome_agreement(model, held)
    summary = {"source": source, "transitions": budget, "train_episodes": len(train_eps),
               "heldout_episodes": len(held), "outcome_agreement": outcome["agreement"],
               "logged_success_rate": outcome["logged_success_rate"],
               "predicted_success_rate": outcome["predicted_success_rate"],
               **{f"H{h}": errors[f"H{h}"] for h in td.HORIZONS}}
    return {"track": TRACK, "summary": summary, "config": {**cfg.__dict__, "heldout_fraction": heldout_fraction,
                                                            "split_seed": split_seed, "stride": stride},
            "heldout_episode_ids": sorted(e.episode_id for e in held), "episodes": outcome["episodes"]}


def compare(sim_result: dict[str, Any], real_result: dict[str, Any]) -> dict[str, Any]:
    """Side by side and the gap (real-trained minus sim-trained) of two results on the same held-out episodes."""
    s, r = sim_result["summary"], real_result["summary"]
    if (s["source"], r["source"]) != ("sim", "real"):
        raise ValueError("pass the sim-trained result first and the real-trained one second")
    if sim_result["heldout_episode_ids"] != real_result["heldout_episode_ids"]:
        raise ValueError("the two results were evaluated on different held-out episodes")
    if s["transitions"] != r["transitions"]:
        raise ValueError("the two models were trained on different numbers of transitions")
    rows = {}
    for h in td.HORIZONS:
        for key in ("cube_cm_median", "cube_deg_median"):
            a, b = s[f"H{h}"][key], r[f"H{h}"][key]
            rows[f"H{h}_{key}"] = {"sim": a, "real": b, "gap": None if a is None or b is None else b - a}
    a, b = s["outcome_agreement"], r["outcome_agreement"]
    rows["outcome_agreement"] = {"sim": a, "real": b, "gap": None if a is None or b is None else b - a}
    return {"track": TRACK, "transitions": s["transitions"], "heldout_episodes": s["heldout_episodes"], "rows": rows}


def _table(cmp: dict[str, Any]) -> str:
    def f(x):
        return "-" if x is None else f"{x:.3f}"
    lines = ["| metric | sim-trained | real-trained | gap (real - sim) |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | {f(v['sim'])} | {f(v['real'])} | {f(v['gap'])} |" for k, v in cmp["rows"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    d = td.Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on one source and evaluate on the held-out real episodes")
    t.add_argument("--source", choices=("sim", "real"), required=True)
    t.add_argument("--sim-records", required=True, type=Path)
    t.add_argument("--real-records", required=True, type=Path)
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--heldout-fraction", type=float, default=0.2)
    t.add_argument("--transitions", type=int, default=None)
    t.add_argument("--split-seed", type=int, default=0)
    t.add_argument("--stride", type=int, default=50, help="steps between evaluation start points")
    for name in ("members", "hidden", "blocks", "steps", "batch", "save_every", "seed"):
        t.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    t.add_argument("--lr", type=float, default=d.lr)
    t.add_argument("--val-fraction", type=float, default=d.val_fraction)
    c = sub.add_parser("compare", help="the gap between a sim-trained and a real-trained result")
    c.add_argument("sim_result", type=Path)
    c.add_argument("real_result", type=Path)
    c.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cfg = td.Config(members=a.members, hidden=a.hidden, blocks=a.blocks, steps=a.steps, batch=a.batch, lr=a.lr,
                        val_fraction=a.val_fraction, seed=a.seed, save_every=a.save_every)
        res = train_and_evaluate(a.source, read_episodes(a.sim_records), read_episodes(a.real_records), a.out, cfg,
                                 a.heldout_fraction, a.transitions, a.split_seed, a.stride)
        res["records"] = {"sim": _records_id(a.sim_records), "real": _records_id(a.real_records)}
        write_json(a.out / "result.json", res, indent=2, newline=True)
        print(json.dumps(res["summary"], indent=1))
    else:
        cmp = compare(json.loads(a.sim_result.read_text()), json.loads(a.real_result.read_text()))
        if a.out is not None:
            write_json(a.out, cmp, indent=2, newline=True)
        print(_table(cmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
