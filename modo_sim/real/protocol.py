# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The Real Push-T Protocol: a fixed policy pack and start poses that any lab with a Push-T rig can run.

A lab runs the protocol's policies from its start poses on a real robot and returns one record per episode (CSV
or JSON). This module checks that log against the protocol and turns it into a result Modo can verify:

* :func:`build_protocol` makes the protocol file (``protocol/real_pusht/protocol.json``): the policies with
  their checkpoint SHA-256 (the Modo policy kit on the Hugging Face Hub at a fixed commit), the start poses
  (T block and pusher, drawn by Modo's Push-T environment from fixed seeds, the same start states as the
  benchmark's first dev seeds), the episode length and control rate, the success rule and the fields every
  episode record must have;
* :func:`validate_episodes` lists every problem in a lab's log: missing or repeated episodes, wrong seeds,
  unknown policies, checkpoints with another hash, a coverage that does not match the reported final pose;
* :func:`score` turns a valid log into real outcomes, and, given a world model's result on the same start states
  (a Fidelity result or a ``{policy: [coverage per start pose]}`` file), into a real-ground-truth result in the
  Fidelity layout (``modo_sim.bench.real_results``).

    python -m modo_sim.real.protocol make  --out protocol/real_pusht/protocol.json
    python -m modo_sim.real.protocol check --protocol protocol/real_pusht/protocol.json --episodes lab.csv
    python -m modo_sim.real.protocol check --protocol protocol/real_pusht/protocol.json --episodes rerun.csv \\
        --baseline lab.csv        # per-pair changes vs an earlier log (advisory)
    python -m modo_sim.real.protocol score --protocol protocol/real_pusht/protocol.json --episodes lab.csv \\
        --world-model-result fidelity_result.json --out real_result.json
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROTOCOL_ID = "modo-real-pusht"
PROTOCOL_VERSION = "1.0"
ENV_ID = "ModoPushT-v0"
FIRST_SEED = 200_000          # the benchmark's first dev start state (modo_sim.bench.splits.DEV_FIRST_SEED)
N_START_POSES = 20
EPISODE_STEPS = 150           # the Fidelity benchmark's default horizon
CONTROL_HZ = 50.0             # one policy step per 0.02 s (10 MuJoCo steps of 2 ms)
SUCCESS_COVERAGE = 0.95
COVERAGE_TOLERANCE = 0.02     # reported coverage may differ this much from the coverage of the reported pose
KIT_REPO = "clickpclick/modo-fidelity-kit"
KIT_REVISION = "593a6f227238d1b248e24752bc8a7f7ed09f4f7a"
# SHA-256 of the kit's checkpoints at KIT_REVISION (the files' LFS object ids on the Hub, read 28 December 2026).
KIT_SHA256 = {
    "dp_pusht_state_step10000": "52087f9e413494d3379a358b165de3f3c36ba53ceadbc0600d894b89a321d49c",
    "dp_pusht_state_step30000": "a6f49556205ea7d5c18a987c6c8315fbcb883dabb57e7b116da32595beb0f408",
    "dp_pusht_state_step50000": "ab732a506b904f517ed3c2b94f7e138965dd4c7b1b7eb47f90f362362931ef07",
    "dp_pusht_state_step70000": "0b518c1a103060f24534b7f81704c710b995c549f540fd2fcedbc30039e3b7cb",
    "dp_pusht_state_step90000": "18a941683e3267567c4946f5df5f75e19e46e32e5567dfdec71e09ecaef4cbdd",
}
EXPERT_EPS = (0.0, 0.25, 0.5)
REQUIRED_FIELDS = ("policy", "start_pose_id", "seed", "steps", "final_t_x", "final_t_y", "final_t_yaw",
                   "final_coverage", "success", "video", "tracker")
OPTIONAL_FIELDS = ("checkpoint_sha256", "date", "operator", "robot", "notes")


# ------------------------------------------------------------------------------------------------ protocol
def policy_pack() -> list[dict]:
    """The ten policies of Modo's mixed pool, with what a lab needs to run each and to prove which one it ran."""
    from modo_sim.bench.policies import make_policy, scripted_source_hash

    pack: list[dict[str, Any]] = [{"policy": name, "kind": "diffusion_policy", "spec": ["dp", f"policies/{name}.pt"],
             "checkpoint": {"repo": KIT_REPO, "revision": KIT_REVISION, "file": f"policies/{name}.pt",
                            "sha256": sha}} for name, sha in KIT_SHA256.items()]
    for eps in EXPERT_EPS:
        pol = make_policy(("expert", eps))
        pack.append({"policy": pol.name, "kind": "scripted_planner", "spec": ["expert", eps],
                     "source_sha256_12": scripted_source_hash(pol),
                     "note": "plans in Modo's simulator from the tracked state; noise drawn with the episode seed"})
    pack.append({"policy": "random", "kind": "reference", "spec": ["random"],
                 "note": "uniform position targets; random generator seeded with the episode seed"})
    pack.append({"policy": "hold", "kind": "reference", "spec": ["hold"], "note": "keeps the pusher where it is"})
    return pack


def start_poses(first_seed: int = FIRST_SEED, n: int = N_START_POSES) -> list[dict]:
    """Start poses drawn by the Push-T environment for seeds ``first_seed .. first_seed + n - 1``.

    The same call as the Fidelity benchmark's physics rollout (``gym.make(ENV_ID).unwrapped.reset(seed=seed)``),
    read back from the simulator: T block pose and pusher position in metres and radians, goal T at the origin.
    """
    import gymnasium as gym

    import modo_sim.env  # noqa: F401  registers the environments

    env = gym.make(ENV_ID, obs_mode="state").unwrapped
    out = []
    try:
        for seed in range(first_seed, first_seed + n):
            env.reset(seed=seed)
            b = env.backend  # type: ignore[attr-defined]
            q, d = b._qpos_idx, b.data
            out.append({"start_pose_id": f"s{seed}", "seed": seed,
                        **{k: round(float(d.qpos[q[k]]), 6) for k in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")}})
    finally:
        env.close()
    return out


def build_protocol(first_seed: int = FIRST_SEED, n: int = N_START_POSES) -> dict:
    """The protocol document (``protocol/real_pusht/protocol.json``)."""
    from modo_sim import __version__

    return {
        "protocol": PROTOCOL_ID, "version": PROTOCOL_VERSION, "env_id": ENV_ID, "modo_sim_version": __version__,
        "frame": {"units": "metres and radians", "origin": "centre of the goal T (target)",
                  "goal_pose": [0.0, 0.0, 0.0],
                  "t_block": "a T of two boxes: bar 18.0 x 4.4 cm centred at (0, +4.4 cm), stem 4.4 x 13.2 cm "
                             "centred at (0, -4.4 cm), in the block's frame; same shape for the goal",
                  "workspace_half_width_m": 0.315},
        "control": {"rate_hz": CONTROL_HZ, "episode_steps": EPISODE_STEPS,
                    "episode_seconds": EPISODE_STEPS / CONTROL_HZ,
                    "observation": "11-D state each step: pusher x, y, pusher vx, vy, T x, y, cos(yaw), sin(yaw), "
                                   "T vx, vy, yaw rate",
                    "action": "pusher position target in [-1, 1] of the workspace half-width (Modo's position "
                              "actions), as the policies output them"},
        "success": {"metric": "final_coverage", "rule": f"final_coverage >= {SUCCESS_COVERAGE}",
                    "coverage": "share of the goal T's area covered by the block at the last step "
                                "(modo_sim.physics.mujoco_backend.MujocoBackend.coverage_from_pose)",
                    "tolerance": COVERAGE_TOLERANCE},
        "start_poses": start_poses(first_seed, n),
        "policies": policy_pack(),
        "episodes": {"required_fields": list(REQUIRED_FIELDS), "optional_fields": list(OPTIONAL_FIELDS),
                     "count": "one per (policy, start pose): every policy from every start pose, exactly once",
                     "seed": "the start pose's seed; it also seeds the policy's own randomness"},
    }


def protocol_sha256(protocol: Mapping[str, Any]) -> str:
    """SHA-256 of the protocol document as canonical JSON (sorted keys, no spaces)."""
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_protocol(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("protocol") != PROTOCOL_ID:
        raise ValueError(f"{path} is not a {PROTOCOL_ID} protocol file")
    return d


# ------------------------------------------------------------------------------------------------ lab logs
def _coerce(rec: Mapping[str, Any]) -> dict:
    out = dict(rec)
    for key in ("seed", "steps"):
        if key in out and out[key] not in (None, ""):
            out[key] = int(float(out[key]))
    for key in ("final_t_x", "final_t_y", "final_t_yaw", "final_coverage"):
        if key in out and out[key] not in (None, ""):
            out[key] = float(out[key])
    if "success" in out and isinstance(out["success"], str):
        s = out["success"].strip().lower()
        out["success"] = True if s in ("1", "true", "yes") else False if s in ("0", "false", "no") else out["success"]
    return out


def read_episodes(path: str | Path) -> list[dict]:
    """A lab's episode log: a CSV with a header row, a JSON list of records or ``{"episodes": [...]}``."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="") as f:
            return [_coerce(r) for r in csv.DictReader(f)]
    d = json.loads(path.read_text())
    recs = d["episodes"] if isinstance(d, dict) else d
    if not isinstance(recs, list):
        raise ValueError(f"{path}: expected a list of episode records")
    return [_coerce(r) for r in recs]


@functools.lru_cache(maxsize=1)
def _backend() -> Any:
    from modo_sim.physics.mujoco_backend import MujocoBackend

    return MujocoBackend()


def _coverage(x: float, y: float, yaw: float) -> float:
    """Coverage of the goal T by a block at (x, y, yaw), as Modo computes it."""
    import numpy as np

    return float(_backend().coverage_from_pose(np.array([x, y]), float(yaw))[0])


def validate_episodes(protocol: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every problem with a lab's log (empty list when it can be scored)."""
    errors: list[str] = []
    policies = {p["policy"]: p for p in protocol["policies"]}
    poses = {p["start_pose_id"]: p for p in protocol["start_poses"]}
    steps = int(protocol["control"]["episode_steps"])
    tol = float(protocol["success"]["tolerance"])
    thr = SUCCESS_COVERAGE
    seen: dict[tuple[str, str], int] = {}
    for i, e in enumerate(episodes):
        where = f"record {i + 1}"
        missing = [k for k in REQUIRED_FIELDS if k not in e or e[k] in (None, "")]
        if missing:
            errors.append(f"{where}: missing {', '.join(missing)}")
            continue
        pol, sid = str(e["policy"]), str(e["start_pose_id"])
        where = f"record {i + 1} ({pol} from {sid})"
        if pol not in policies:
            errors.append(f"{where}: policy {pol!r} is not in the protocol")
            continue
        if sid not in poses:
            errors.append(f"{where}: start pose {sid!r} is not in the protocol")
            continue
        seen[(pol, sid)] = seen.get((pol, sid), 0) + 1
        if int(e["seed"]) != int(poses[sid]["seed"]):
            errors.append(f"{where}: seed {e['seed']} but start pose {sid} has seed {poses[sid]['seed']}")
        if int(e["steps"]) != steps:
            errors.append(f"{where}: {e['steps']} steps, the protocol has {steps}")
        ck = policies[pol].get("checkpoint")
        if ck and e.get("checkpoint_sha256") not in (None, "") and str(e["checkpoint_sha256"]).lower() != ck["sha256"]:
            errors.append(f"{where}: checkpoint SHA-256 {e['checkpoint_sha256']} is not the protocol's {ck['sha256']}")
        if ck and e.get("checkpoint_sha256") in (None, ""):
            errors.append(f"{where}: checkpoint_sha256 is required for checkpoint policies")
        cov = e["final_coverage"]
        if not isinstance(cov, float) or not math.isfinite(cov) or not 0.0 <= cov <= 1.0:
            errors.append(f"{where}: final_coverage {cov!r} is not a number in [0, 1]")
            continue
        if not all(isinstance(e[k], float) and math.isfinite(e[k]) for k in ("final_t_x", "final_t_y", "final_t_yaw")):
            errors.append(f"{where}: the final pose must be finite numbers")
            continue
        recomputed = _coverage(e["final_t_x"], e["final_t_y"], e["final_t_yaw"])
        if abs(recomputed - cov) > tol:
            errors.append(f"{where}: final_coverage {cov:.3f} but the reported final pose covers {recomputed:.3f}")
        if not isinstance(e["success"], bool):
            errors.append(f"{where}: success must be true or false")
        elif e["success"] != (cov >= thr):
            errors.append(f"{where}: success {e['success']} does not follow the rule final_coverage >= {thr}")
        for key in ("video", "tracker"):
            if not isinstance(e[key], str) or not e[key].strip():
                errors.append(f"{where}: {key} must be a non-empty text")
    for pair, n in seen.items():
        if n > 1:
            errors.append(f"{pair[0]} from {pair[1]}: {n} records, expected one")
    for pol in policies:
        absent = [sid for sid in poses if (pol, sid) not in seen]
        if absent:
            errors.append(f"{pol}: no record for {len(absent)} start pose(s): {', '.join(absent[:5])}"
                          + (" ..." if len(absent) > 5 else ""))
    return errors


def real_outcomes(protocol: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]]
                  ) -> tuple[dict[str, list[float]], dict[str, list[dict]], list[str]]:
    """Per-policy real final coverages and provenance records, in the protocol's order of start poses."""
    ids = [p["start_pose_id"] for p in protocol["start_poses"]]
    by = {(str(e["policy"]), str(e["start_pose_id"])): e for e in episodes}
    scores, prov = {}, {}
    for p in protocol["policies"]:
        name = p["policy"]
        scores[name] = [float(by[(name, sid)]["final_coverage"]) for sid in ids]
        prov[name] = [{"start_pose_id": sid,
                       **{k: by[(name, sid)][k] for k in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS)
                          if k in by[(name, sid)] and k not in ("policy", "start_pose_id")}} for sid in ids]
    return scores, prov, ids


def world_model_scores(doc: Mapping[str, Any], protocol: Mapping[str, Any]) -> tuple[str, dict[str, list[float]]]:
    """A world model's final coverages per policy on the protocol's start poses.

    Accepts a Fidelity result (``policies[*].wm_final_coverage_per_seed`` over seeds ``summary.first_seed`` on;
    the protocol's seeds must be among them) or ``{"world_model": name, "scores": {policy: [coverages]}}`` with
    one value per protocol start pose.
    """
    seeds = [int(p["seed"]) for p in protocol["start_poses"]]
    names = [p["policy"] for p in protocol["policies"]]
    if "scores" in doc:
        sc = {k: [float(x) for x in v] for k, v in doc["scores"].items()}
        wm = str(doc.get("world_model", "world_model"))
    else:
        s = doc["summary"]
        if s.get("env_id", ENV_ID) != ENV_ID:
            raise ValueError(f"the world-model result is for {s.get('env_id')}, not {ENV_ID}")
        if int(s.get("horizon", EPISODE_STEPS)) != EPISODE_STEPS:
            raise ValueError(f"the world-model result has horizon {s.get('horizon')}, the protocol {EPISODE_STEPS}")
        first = int(s.get("first_seed") if s.get("first_seed") is not None else FIRST_SEED)
        idx = [sd - first for sd in seeds]
        n = int(s.get("seeds", 0))
        if min(idx) < 0 or max(idx) >= n:
            raise ValueError(f"the world-model result covers seeds {first}..{first + n - 1}, not the protocol's "
                             f"{seeds[0]}..{seeds[-1]}")
        rows = {r["policy"]: r["wm_final_coverage_per_seed"] for r in doc["policies"]}
        sc = {k: [float(rows[k][i]) for i in idx] for k in rows}
        wm = str(s.get("world_model", "world_model"))
    missing = [p for p in names if p not in sc]
    if missing:
        raise ValueError(f"the world-model result has no scores for {', '.join(missing)}")
    bad = [p for p in names if len(sc[p]) != len(seeds)]
    if bad:
        raise ValueError(f"{', '.join(bad)}: need one world-model value per start pose ({len(seeds)})")
    return wm, {p: sc[p] for p in names}


def score(protocol: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]],
          world_model_result: Mapping[str, Any] | None = None, lab: str | None = None) -> dict:
    """A valid log as a result document.

    With ``world_model_result``: a real-ground-truth result in the Fidelity layout (``real_results.build``), with
    ranking metrics and verdicts between the real outcomes and the world model's. Without: the real outcomes
    alone (``kind: "real_protocol_outcomes"``), with each policy's mean coverage and success rate.
    Raises ValueError listing the problems if the log is not valid.
    """
    problems = validate_episodes(protocol, episodes)
    if problems:
        raise ValueError(f"{len(problems)} problem(s) in the episode log: " + "; ".join(problems[:20]))
    scores, prov, ids = real_outcomes(protocol, episodes)
    # "real_protocol", not "protocol": summary.protocol names a Fidelity protocol and must be absent here
    meta = {"real_protocol": f"{PROTOCOL_ID} {protocol['version']}",
            "real_protocol_sha256": protocol_sha256(protocol), "lab": lab,
            "episode_steps": protocol["control"]["episode_steps"], "control_hz": protocol["control"]["rate_hz"]}
    if world_model_result is None:
        rows = [{"policy": p, "gt_final_coverage": sum(v) / len(v),
                 "gt_success_rate": sum(c >= SUCCESS_COVERAGE for c in v) / len(v),
                 "gt_final_coverage_per_seed": v, "episodes": prov[p]} for p, v in scores.items()]
        return {"summary": {"kind": "real_protocol_outcomes", "env_id": ENV_ID, "ground_truth": "real",
                            "seeds": len(ids), "start_pose_ids": ids, **meta}, "policies": rows}
    from modo_sim.bench import real_results as rr

    wm, wsc = world_model_scores(world_model_result, protocol)
    return rr.build({p: (scores[p], wsc[p]) for p in scores}, prov, ids, world_model=wm, env_id=ENV_ID, **meta)


# ------------------------------------------------------------------------------------------------ two logs
def _pair_key(rec: Mapping[str, Any]) -> tuple[str, str]:
    return str(rec.get("policy")), str(rec.get("start_pose_id"))


def compare_logs(baseline: Sequence[Mapping[str, Any]], episodes: Sequence[Mapping[str, Any]]) -> dict:
    """Per-pair comparison of an episode log with a baseline log (issue #566). Advisory only.

    Episodes are matched by ``(policy, start_pose_id)``, never by row order or trial number. Returns
    ``missing`` (pairs in the baseline but not in the log), ``unexpected`` (in the log but not the baseline),
    ``duplicates`` (pairs that appear more than once in either log, with the log named) and ``flips`` (matched
    pairs whose success changed, with both coverages and the change). Pairs that repeat are left out of the flips,
    because which of their records to match is ambiguous.
    """
    def index(recs: Sequence[Mapping[str, Any]], name: str) -> tuple[dict, list[dict]]:
        seen: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for r in recs:
            seen.setdefault(_pair_key(r), []).append(r)
        dups = [{"log": name, "policy": k[0], "start_pose_id": k[1], "count": len(v)}
                for k, v in sorted(seen.items()) if len(v) > 1]
        return seen, dups

    base, dup_b = index(baseline, "baseline")
    cur, dup_c = index(episodes, "episodes")
    missing = [{"policy": k[0], "start_pose_id": k[1]} for k in sorted(set(base) - set(cur))]
    unexpected = [{"policy": k[0], "start_pose_id": k[1]} for k in sorted(set(cur) - set(base))]
    flips = []
    for k in sorted(set(base) & set(cur)):
        if len(base[k]) != 1 or len(cur[k]) != 1:
            continue
        b, c = base[k][0], cur[k][0]
        if bool(b.get("success")) == bool(c.get("success")):
            continue
        cb, cc = b.get("final_coverage"), c.get("final_coverage")
        delta = round(float(cc) - float(cb), 4) if isinstance(cb, (int, float)) and isinstance(cc, (int, float)) else None
        flips.append({"policy": k[0], "start_pose_id": k[1],
                      "change": "success_to_failure" if b.get("success") else "failure_to_success",
                      "baseline_coverage": cb, "coverage": cc, "coverage_change": delta})
    return {"missing": missing, "unexpected": unexpected, "duplicates": dup_b + dup_c, "flips": flips,
            "matched": len(set(base) & set(cur))}


def format_comparison(cmp: Mapping[str, Any]) -> list[str]:
    """The comparison as report lines, one per finding."""
    lines = [f"missing vs baseline: {m['policy']} {m['start_pose_id']}" for m in cmp["missing"]]
    lines += [f"unexpected vs baseline: {m['policy']} {m['start_pose_id']}" for m in cmp["unexpected"]]
    lines += [f"duplicate in {d['log']}: {d['policy']} {d['start_pose_id']} x{d['count']}" for d in cmp["duplicates"]]
    for f in cmp["flips"]:
        ch = "" if f["coverage_change"] is None else f" (coverage {f['baseline_coverage']} -> {f['coverage']}, {f['coverage_change']:+})"
        lines.append(f"{f['change'].replace('_', ' ')}: {f['policy']} {f['start_pose_id']}{ch}")
    return lines


# ------------------------------------------------------------------------------------------------ command line
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m modo_sim.real.protocol", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="write the protocol file")
    mk.add_argument("--out", type=Path, required=True)
    for name in ("check", "score"):
        q = sub.add_parser(name, help="check a lab's episode log" if name == "check" else "score a lab's episode log")
        q.add_argument("--protocol", type=Path, required=True)
        q.add_argument("--episodes", type=Path, required=True, help="CSV or JSON episode log")
        if name == "check":
            q.add_argument("--baseline", type=Path, default=None,
                           help="an earlier log of the same protocol: report per-pair changes (advisory, exit code unchanged)")
        if name == "score":
            q.add_argument("--world-model-result", type=Path, default=None,
                           help="Fidelity result or {world_model, scores} file on the protocol's start states")
            q.add_argument("--lab", default=None, help="name of the lab, stored in the result")
            q.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "make":
        doc = build_protocol()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {a.out} (sha256 {protocol_sha256(doc)})")
        return 0
    proto = load_protocol(a.protocol)
    eps = read_episodes(a.episodes)
    if a.cmd == "check":
        problems = validate_episodes(proto, eps)
        for m in problems:
            print(m)
        print(f"{len(eps)} records, {len(problems)} problem(s)")
        if a.baseline is not None:
            base = read_episodes(a.baseline)
            print(f"\ncomparison with {a.baseline} (advisory; matched by policy and start_pose_id)")
            base_problems = validate_episodes(proto, base)
            if base_problems or problems:
                # a pose missing from both logs would still match pair by pair, so both must pass the protocol first
                for m in base_problems:
                    print(f"baseline: {m}")
                print("comparison skipped: both logs must pass the protocol check first")
            else:
                cmp = compare_logs(base, eps)
                findings = format_comparison(cmp)
                for m in findings:
                    print(m)
                print(f"{cmp['matched']} matched pairs, {len(findings)} finding(s)")
        return 1 if problems else 0
    wm_doc = json.loads(a.world_model_result.read_text()) if a.world_model_result else None
    try:
        doc = score(proto, eps, wm_doc, lab=a.lab)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
