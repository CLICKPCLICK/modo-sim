# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Actuator model from real Push-T logs (issue #464): fit gain, delay, lag and noise, then see how it moves rankings.

    # fit from a local copy of the real Push-T dataset (LeRobot layout)
    python benchmarks/actuator_model.py fit --dataset path/to/columbia_cairlab_pusht_real --out actuator_pusht.json
    # oracle (physics) ranking of a pool with Modo's ideal pusher and with the fitted actuator
    python benchmarks/actuator_model.py rank --model actuator_pusht.json --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --seeds 30 --out-dir runs/actuator_model

``fit`` pairs each frame's commanded pusher displacement (``action[:2]``) with the achieved one (the change of
``observation.state[:2]`` to the next frame), fits ``modo_sim.real.actuator`` at the data's rate and stores the model
at that rate and at Modo's 50 Hz control rate. ``rank`` runs every policy from the benchmark's start states with the
ideal pusher and with ``gym.make(..., actuator=...)``, appending each finished episode to ``OUT_DIR/episodes.jsonl``
(a rerun skips those already there), and writes ``OUT_DIR/actuator_model.json``: mean final coverages, Spearman and
Kendall tau-b between the two rankings, and the policies that change rank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.real.actuator import ActuatorModel, fit  # noqa: E402

ENV_ID = "ModoPushT-v0"
CONTROL_HZ = 50.0


def pairs_from_lerobot(root: Path, axes: int = 2, source: str = "lerobot/columbia_cairlab_pusht_real"):
    """(commanded, achieved) displacement arrays per episode, and the dataset's frame rate."""
    from modo_sim.real.lerobot import ColumnMap, load_lerobot

    eps = load_lerobot(root, ColumnMap(source=source, reward=None))
    pairs = []
    for e in eps:
        pos = np.asarray(e.observations["state"], float)[:, :axes]
        cmd = np.asarray(e.actions, float)[:, :axes]
        if len(pos) >= 3:
            pairs.append((cmd[:-1], np.diff(pos, axis=0)))
    return pairs, float(eps[0].rate_hz or 10.0), len(eps)


def do_fit(a) -> int:
    pairs, rate, n_eps = pairs_from_lerobot(a.dataset)
    r = fit(pairs, rate_hz=rate, max_delay=a.max_delay)
    m: ActuatorModel = r["model"]
    doc = {"dataset": str(a.dataset.name), "episodes": n_eps, "rows": r["n"], "r2": r["r2"],
           "per_delay": {str(k): v for k, v in r["per_delay"].items()},
           "fitted": m.to_dict(), "time_constant_s": m.time_constant_s,
           "control": m.at_rate(CONTROL_HZ).to_dict()}
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"gain {m.gain:.3f}, delay {m.delay} step(s) at {rate:g} Hz, lag {m.lag:.3f} "
          f"(time constant {m.time_constant_s * 1000:.0f} ms), noise {m.noise * 1000:.2f} mm/step, R^2 {r['r2']:.3f}")
    return 0


def rollout(spec: tuple, seed: int, actuator: dict | None, horizon: int) -> float:
    import gymnasium as gym

    import modo_sim.env  # noqa: F401
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import reset_policy

    policy = make_policy(spec)
    kw = {"actuator": actuator} if actuator else {}
    env = gym.make(ENV_ID, obs_mode="state", action_mode="position", **kw).unwrapped
    try:
        obs, info = env.reset(seed=seed)
        reset_policy(policy, seed)
        states, cov = [obs["state"]], info["coverage"]
        for _ in range(horizon):
            obs, _, _, _, info = env.step(policy(states))
            states.append(obs["state"])
            cov = info["coverage"]
        return float(cov)
    finally:
        env.close()


def do_rank(a) -> int:
    from modo_sim.bench.metrics import kendall_tau_b, spearman
    from modo_sim.bench.policies import make_policy

    doc = json.loads(a.model.read_text())
    model = ActuatorModel.from_dict(doc["control"] if "control" in doc else doc)
    if model.rate_hz != CONTROL_HZ:
        model = model.at_rate(CONTROL_HZ)
    settings = {"ideal": None, "fitted": model.to_dict()}
    specs = [("dp", str(p)) for p in a.policies] + [("expert", float(e)) for e in a.expert_eps]
    if not a.no_references:
        specs += [("random",), ("hold",)]
    if len(specs) < 3:
        raise SystemExit("need at least three policies")
    names = [make_policy(s).name for s in specs]
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log = a.out_dir / "episodes.jsonl"
    done: dict[tuple[str, str, int], float] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[(r["setting"], r["policy"], r["seed"])] = r["final_coverage"]
    with open(log, "a") as f:
        for setting, act in settings.items():
            for spec, name in zip(specs, names):
                for seed in seeds:
                    if (setting, name, seed) in done:
                        continue
                    cov = rollout(spec, seed, act, a.horizon)
                    done[(setting, name, seed)] = cov
                    f.write(json.dumps({"setting": setting, "policy": name, "seed": seed, "final_coverage": cov}) + "\n")
                    f.flush()
    mean = {st: {n: float(np.mean([done[(st, n, s)] for s in seeds])) for n in names} for st in settings}
    u, v = np.array([mean["ideal"][n] for n in names]), np.array([mean["fitted"][n] for n in names])
    r0 = {n: i for i, n in enumerate(sorted(names, key=lambda n: -mean["ideal"][n]))}
    r1 = {n: i for i, n in enumerate(sorted(names, key=lambda n: -mean["fitted"][n]))}
    out = {"env_id": ENV_ID, "horizon": a.horizon, "first_seed": a.first_seed, "seeds": a.seeds,
           "actuator": model.to_dict(), "model_file": str(a.model), "mean_final_coverage": mean,
           "spearman": float(spearman(u, v)), "kendall_tau_b": float(kendall_tau_b(u, v)),
           "rank_moves": {n: r1[n] - r0[n] for n in names if r1[n] != r0[n]}}
    (a.out_dir / "actuator_model.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"ideal vs fitted actuator: Spearman {out['spearman']:.3f}, Kendall {out['kendall_tau_b']:.3f}, "
          f"{len(out['rank_moves'])} policies change rank")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the actuator model from a local LeRobot copy of the real Push-T data")
    f.add_argument("--dataset", type=Path, required=True)
    f.add_argument("--max-delay", type=int, default=4)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rank", help="oracle ranking with the ideal pusher and with the fitted actuator")
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--policies", nargs="*", default=[])
    r.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    r.add_argument("--no-references", action="store_true")
    r.add_argument("--seeds", type=int, default=30)
    r.add_argument("--first-seed", type=int, default=200_000)
    r.add_argument("--horizon", type=int, default=150)
    r.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    return do_fit(a) if a.cmd == "fit" else do_rank(a)


if __name__ == "__main__":
    raise SystemExit(main())
