# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start states matched to real data (issue #466): does the physics ranking change when starts look like real ones?

Modo draws start states uniformly; the real Push-T dataset has its own start distribution. This fits that
distribution (``modo_sim.real.start_states``), stores a start list drawn from it with its SHA-256, and ranks a pool
of policies by Modo's physics (the oracle) on the uniform starts and on the real-matched starts:

    # once: fit and store a real-matched start list from the real Push-T track file
    python benchmarks/start_distribution.py fit --track $MODO_REAL_DIR/real_pusht_track.npz --n 30 \\
        --out benchmarks/splits/real_matched_starts.json
    # rank the pool on both start sets
    python benchmarks/start_distribution.py rank --starts benchmarks/splits/real_matched_starts.json \\
        --policies kit/policies/*.pt --expert-eps 0 0.25 0.5 --uniform-seeds 30 --out-dir runs/start_distribution

``rank`` appends one line per finished (start set, policy, start) episode to ``OUT_DIR/episodes.jsonl`` and skips
those already there, so an interrupted run continues where it stopped. ``OUT_DIR/start_distribution.json`` holds
each policy's mean final coverage on both start sets, the Spearman and Kendall tau-b between the two rankings and
the policies that change rank.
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

from modo_sim.real import start_states as ss  # noqa: E402

ENV_ID = "ModoPushT-v0"


def fit(a) -> int:
    from modo_sim.real.records import from_track

    z = np.load(a.track, allow_pickle=False)
    scale = float(a.scale if a.scale is not None else z["scale"])
    eps = from_track(z)
    real = ss.real_starts(eps, scale, goal=a.goal)
    sampler = ss.StartSampler(real["starts"])
    doc = ss.make_start_list(sampler.sample(a.n, a.sample_seed), source={
        "track": a.track.name, "real_episodes": len(real["episodes"]), "skipped_episodes": len(real["skipped"]),
        "goal_real_frame": real["goal"], "scale": scale, "sample_seed": a.sample_seed,
        "bandwidth": [round(float(b), 6) for b in sampler.bandwidth], "clearance": sampler.clearance})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {a.out}: {doc['n']} starts from {len(real['episodes'])} real episodes (sha256 {doc['sha256']})")
    return 0


def rollout(spec: tuple, start: dict, real: bool, horizon: int) -> float:
    """Final coverage of one physics episode (position actions, as the benchmark's physics rollout)."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import reset_policy

    policy = make_policy(spec)
    env = gym.make(ENV_ID, obs_mode="state", action_mode="position").unwrapped
    try:
        pose = {k: start[k] for k in ss.KEYS} if real else None
        obs, info = env.reset(seed=int(start["id"]), options={"start_pose": pose} if pose else None)
        reset_policy(policy, int(start["id"]))
        states, cov = [obs["state"]], info["coverage"]
        for _ in range(horizon):
            obs, _, _, _, info = env.step(policy(states))
            states.append(obs["state"])
            cov = info["coverage"]
        return float(cov)
    finally:
        env.close()


def rank(a) -> int:
    from modo_sim.bench.metrics import kendall_tau_b, spearman
    from modo_sim.bench.policies import make_policy

    starts_doc = ss.load_start_list(a.starts)
    sets = {"uniform": ss.uniform_starts(a.uniform_seeds, a.first_seed), "real": starts_doc["poses"]}
    specs = [("dp", str(p)) for p in a.policies] + [("expert", float(e)) for e in a.expert_eps]
    if not a.no_references:
        specs += [("random",), ("hold",)]
    if len(specs) < 3:
        raise SystemExit("need at least three policies")
    names = [make_policy(s).name for s in specs]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log = a.out_dir / "episodes.jsonl"
    done: dict[tuple[str, str, int], float] = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[(r["set"], r["policy"], r["start"])] = r["final_coverage"]
    with open(log, "a") as f:
        for set_name, starts in sets.items():
            for spec, name in zip(specs, names):
                for s in starts:
                    key = (set_name, name, int(s["id"]))
                    if key in done:
                        continue
                    cov = rollout(spec, s, set_name == "real", a.horizon)
                    done[key] = cov
                    f.write(json.dumps({"set": set_name, "policy": name, "start": int(s["id"]), "final_coverage": cov}) + "\n")
                    f.flush()
    mean = {sn: {n: float(np.mean([done[(sn, n, int(s["id"]))] for s in st])) for n in names} for sn, st in sets.items()}
    u, r = np.array([mean["uniform"][n] for n in names]), np.array([mean["real"][n] for n in names])
    ru = {n: i for i, n in enumerate(sorted(names, key=lambda n: -mean["uniform"][n]))}
    rr = {n: i for i, n in enumerate(sorted(names, key=lambda n: -mean["real"][n]))}
    out = {"env_id": ENV_ID, "horizon": a.horizon, "uniform": {"first_seed": a.first_seed, "n": a.uniform_seeds},
           "real": {"file": str(a.starts), "sha256": starts_doc["sha256"], "n": starts_doc["n"],
                    "source": starts_doc["source"]},
           "mean_final_coverage": mean, "spearman": float(spearman(u, r)), "kendall_tau_b": float(kendall_tau_b(u, r)),
           "rank_moves": {n: rr[n] - ru[n] for n in names if rr[n] != ru[n]}}
    (a.out_dir / "start_distribution.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"uniform vs real-matched starts: Spearman {out['spearman']:.3f}, Kendall {out['kendall_tau_b']:.3f}, "
          f"{len(out['rank_moves'])} policies change rank")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the real start distribution and write a start list")
    f.add_argument("--track", type=Path, required=True, help="real_pusht_track.npz")
    f.add_argument("--scale", type=float, default=None, help="real T / Modo T (default: the track file's)")
    f.add_argument("--goal", type=float, nargs=3, default=None, help="goal x y yaw in the real frame")
    f.add_argument("--n", type=int, default=30)
    f.add_argument("--sample-seed", type=int, default=0)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rank", help="rank a pool by physics on uniform and real-matched starts")
    r.add_argument("--starts", type=Path, required=True)
    r.add_argument("--policies", nargs="*", default=[])
    r.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    r.add_argument("--no-references", action="store_true")
    r.add_argument("--uniform-seeds", type=int, default=30)
    r.add_argument("--first-seed", type=int, default=200_000)
    r.add_argument("--horizon", type=int, default=150)
    r.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    return fit(a) if a.cmd == "fit" else rank(a)


if __name__ == "__main__":
    raise SystemExit(main())
