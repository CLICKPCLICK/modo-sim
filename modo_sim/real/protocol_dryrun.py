# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dry run of the Real Push-T Protocol with MuJoCo standing in for the robot (issue #424).

Before any lab runs the protocol, this proves it end to end. MuJoCo plays the robot: each episode is run in the
protocol's way, from the protocol's seed and for its number of steps, and logged in the lab format, one CSV row
per episode as in ``protocol/real_pusht/episodes_template.csv``. The protocol's own checker and scorer
(``modo_sim.real.protocol``) then read that log, and the scored outcomes are compared with the direct Fidelity
Benchmark result for the same policies and start states. The two must match.

The simulated robot drives the pusher as the benchmark does: each step the policy gives a position target, and the
pusher moves at most 2 cm towards it (the benchmark's matched execution, ``modo_sim.bench.protocol``). It reads the
final T pose from the simulator, as a lab reads it from its tracker.

    python -m modo_sim.real.protocol_dryrun --policies expert_eps0 random hold --poses 3 --out-dir runs/dry_run
    python -m modo_sim.real.protocol_dryrun --kit-dir kit --out-dir runs/dry_run_full    # the whole pack

Writes ``OUT_DIR/protocol.json`` (the protocol cut to the chosen policies and poses), ``OUT_DIR/episodes.csv``
(the log), ``OUT_DIR/benchmark.json`` (the direct benchmark result), ``OUT_DIR/scored.json`` (the protocol scorer's
result, with the benchmark as the "world model") and ``OUT_DIR/dry_run.json`` (whether they match). The
checkpoint policies need the Modo policy kit (``--kit-dir``: the folder with ``policies/*.pt``). Episodes already in
``episodes.csv`` are kept when the command runs again, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from modo_sim.real import protocol as rp

COLUMNS = (*rp.REQUIRED_FIELDS, *rp.OPTIONAL_FIELDS)
MATCH_TOLERANCE = 1e-6        # same simulator, same commands: coverages agree to float precision


def cut_protocol(protocol: Mapping[str, Any], policies: Sequence[str] | None = None,
                 poses: int | None = None) -> dict:
    """The protocol restricted to ``policies`` (names; all by default) and its first ``poses`` start poses."""
    out = json.loads(json.dumps(protocol))
    if policies is not None:
        known = {p["policy"] for p in out["policies"]}
        unknown = [p for p in policies if p not in known]
        if unknown:
            raise ValueError(f"not in the protocol's pack: {', '.join(unknown)}")
        out["policies"] = [p for p in out["policies"] if p["policy"] in set(policies)]
    if poses is not None:
        out["start_poses"] = out["start_poses"][:int(poses)]
    return out


def _spec(entry: Mapping[str, Any], kit_dir: Path | None) -> tuple:
    spec = tuple(entry["spec"])
    if spec[0] == "dp":
        if kit_dir is None:
            raise ValueError(f"{entry['policy']} is a checkpoint policy: pass --kit-dir (the Modo policy kit)")
        return ("dp", str(kit_dir / spec[1]))
    return spec


def simulate_episode(entry: Mapping[str, Any], pose: Mapping[str, Any], steps: int,
                     kit_dir: Path | None = None) -> dict:
    """One protocol episode with MuJoCo as the robot, as a lab-format record."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401  registers the environments
    from modo_sim.bench.policies import make_policy, to_delta
    from modo_sim.bench.protocol import episode_target, reset_policy

    spec = _spec(entry, kit_dir)
    policy = make_policy(spec)
    seed = int(pose["seed"])
    env = gym.make(rp.ENV_ID, obs_mode="state", action_mode="delta").unwrapped
    try:
        obs, info = env.reset(seed=seed)
        reset_policy(policy, seed, episode_target(rp.ENV_ID, seed))
        b = env.backend  # type: ignore[attr-defined]
        states = [obs["state"]]
        for _ in range(steps):
            target = policy(states)
            obs, _, _, _, info = env.step(to_delta(target, states[-1][:2], b))
            states.append(obs["state"])
        xy, yaw, _ = b.get_t_block_state()
        cov = float(info["coverage"])
    finally:
        env.close()
    rec: dict[str, Any] = {
        "policy": entry["policy"], "start_pose_id": pose["start_pose_id"], "seed": seed, "steps": steps,
        "final_t_x": float(xy[0]), "final_t_y": float(xy[1]), "final_t_yaw": float(yaw), "final_coverage": cov,
        "success": cov >= rp.SUCCESS_COVERAGE, "video": "none (dry run in MuJoCo)",
        "tracker": "simulator state (dry run)", "robot": "MuJoCo (dry run)", "operator": "dry run"}
    if spec[0] == "dp":
        rec["checkpoint_sha256"] = hashlib.sha256(Path(spec[1]).read_bytes()).hexdigest()
    return rec


def write_log(path: Path, episodes: Sequence[Mapping[str, Any]]) -> None:
    """The lab-format CSV (the template's columns), written atomically."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        for e in episodes:
            w.writerow({k: ("" if e.get(k) is None else repr(e[k]) if isinstance(e.get(k), float) else e[k])
                        for k in COLUMNS})
    tmp.replace(path)


def benchmark_result(protocol: Mapping[str, Any], kit_dir: Path | None = None) -> dict:
    """The direct Fidelity result (physics oracle) for the protocol's policies and start states."""
    from modo_sim.bench.fidelity import run_benchmark

    seeds = [int(p["seed"]) for p in protocol["start_poses"]]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("the dry run compares consecutive start seeds")
    specs = [_spec(p, kit_dir) for p in protocol["policies"]]
    res = run_benchmark("oracle", extra_specs=specs, references=False, expert_eps=[], seeds=len(seeds),
                        first_seed=seeds[0], horizon=int(protocol["control"]["episode_steps"]), bootstrap=0,
                        verbose=False)
    res["summary"]["first_seed"] = seeds[0]
    return res


def compare(scored: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict:
    """Per policy, the largest difference between the dry run's logged coverages and the benchmark's physics."""
    direct = {r["policy"]: r["gt_final_coverage_per_seed"] for r in benchmark["policies"]}
    rows, worst = {}, 0.0
    for r in scored["policies"]:
        logged = r["gt_final_coverage_per_seed"]
        if r["policy"] not in direct:
            raise ValueError(f"{r['policy']} is not in the benchmark result")
        diff = max(abs(a - b) for a, b in zip(logged, direct[r["policy"]]))
        rows[r["policy"]] = {"max_abs_coverage_difference": diff,
                             "dry_run_mean_coverage": sum(logged) / len(logged),
                             "benchmark_mean_coverage": sum(direct[r["policy"]]) / len(logged)}
        worst = max(worst, diff)
    return {"match": worst <= MATCH_TOLERANCE, "tolerance": MATCH_TOLERANCE, "max_abs_coverage_difference": worst,
            "per_policy": rows}


def dry_run(out_dir: str | Path, policies: Sequence[str] | None = None, poses: int | None = None,
            kit_dir: str | Path | None = None, protocol: Mapping[str, Any] | None = None, log=print) -> dict:
    """The whole dry run; returns the comparison (also written to ``OUT_DIR/dry_run.json``)."""
    from modo_sim.bench.resume import write_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kit = Path(kit_dir) if kit_dir is not None else None
    proto = cut_protocol(protocol if protocol is not None else rp.build_protocol(), policies, poses)
    write_json(out / "protocol.json", proto, newline=True)
    steps = int(proto["control"]["episode_steps"])
    log_path = out / "episodes.csv"
    done = {(e["policy"], e["start_pose_id"]): e for e in rp.read_episodes(log_path)} if log_path.exists() else {}
    episodes = []
    for entry in proto["policies"]:
        for pose in proto["start_poses"]:
            key = (entry["policy"], pose["start_pose_id"])
            if key not in done:
                done[key] = simulate_episode(entry, pose, steps, kit)
                write_log(log_path, list(done.values()))
                log(f"{key[0]} from {key[1]}: coverage {done[key]['final_coverage']:.3f}")
            episodes.append(done[key])
    logged = rp.read_episodes(log_path)            # score what was written, as a lab's log is scored
    problems = rp.validate_episodes(proto, logged)
    if problems:
        raise ValueError("the dry-run log fails the protocol's checks: " + "; ".join(problems[:10]))
    bench_path = out / "benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else benchmark_result(proto, kit)
    write_json(bench_path, bench, newline=True)
    scored = rp.score(proto, logged, bench, lab="dry run (MuJoCo)")
    write_json(out / "scored.json", scored, newline=True)
    result = {"protocol_sha256": rp.protocol_sha256(proto), "policies": [p["policy"] for p in proto["policies"]],
              "start_poses": len(proto["start_poses"]), "episodes": len(logged), **compare(scored, bench)}
    write_json(out / "dry_run.json", result, indent=2, newline=True)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m modo_sim.real.protocol_dryrun", description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policies", nargs="*", default=None, help="names from the pack (default: all)")
    p.add_argument("--poses", type=int, default=None, help="the first N start poses (default: all 20)")
    p.add_argument("--kit-dir", type=Path, default=None, help="the Modo policy kit (for the checkpoint policies)")
    a = p.parse_args(argv)
    res = dry_run(a.out_dir, a.policies, a.poses, a.kit_dir)
    print(f"{res['episodes']} episodes; largest coverage difference to the benchmark "
          f"{res['max_abs_coverage_difference']:.2e}: {'match' if res['match'] else 'MISMATCH'}")
    return 0 if res["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
