"""Does a world model see where physics turns a policy's success into failure?

The T block's friction or mass is scanned in steps. At every value each policy runs in MuJoCo (true
success) and inside the world model, which starts from that physics' context frames (imagined success).
A world model trained at nominal physics that reads the change from its context should follow the true
success rate down; one that does not keeps predicting the nominal outcome. Boundary pairs, order accuracy,
gap error and the understated share follow modo_sim.bench.boundary (after WorldFailBench, Zhang et al. 2026),
here with exact physics instead of ten real rollouts per condition.

    python benchmarks/failure_boundary.py --world-model oracle --factor friction --seeds 40 \\
        --out research/results/push_t/failure_boundary_oracle_friction.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from modo_sim.bench.boundary import boundary_agreement, pooled_boundary
from modo_sim.bench.fidelity import SUCCESS_COVERAGE
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

T_JOINTS = ("t_x", "t_y", "t_yaw")
T_GEOMS = ("t_block_bar", "t_block_stem")
SCANS = {"friction": [0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0],
         "mass": [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]}


def _scale_attr(xml: str, names, attr: str, k: float, tag: str) -> str:
    def repl(m: re.Match) -> str:
        el = m.group(0)
        if not any(f'name="{n}"' in el for n in names):
            return el
        return re.sub(rf'{attr}="([\d.eE+-]+)"', lambda v: f'{attr}="{float(v.group(1)) * k:.6g}"', el)
    return re.sub(rf"<{tag}\b[^>]*/>", repl, xml)


def variant_xml(base: str, factor: str, k: float) -> str:
    """The Push-T scene with the T block's friction (joint friction loss and damping) or density scaled by k."""
    if factor == "friction":
        return _scale_attr(_scale_attr(base, T_JOINTS, "frictionloss", k, "joint"), T_JOINTS, "damping", k, "joint")
    if factor == "mass":
        return _scale_attr(base, T_GEOMS, "density", k, "geom")
    raise ValueError(factor)


def _run_value(job) -> dict:
    factor, k, xml_dir, args = job
    import gymnasium as gym

    import modo_sim.env  # noqa: F401  (registers the base tasks)
    from modo_sim.bench.fidelity import run_benchmark

    base = DEFAULT_SCENE_PATH.read_text()
    xml = Path(xml_dir) / f"push_t_{factor}_{k:g}.xml"
    xml.write_text(variant_xml(base, factor, k))
    if xml.read_text() == base and k != 1.0:
        raise RuntimeError(f"scan value {factor}={k} left the scene unchanged")
    env_id = f"ModoPushTBoundary-{factor}-{str(k).replace('.', 'p')}-v0"
    if env_id not in gym.registry:
        gym.register(id=env_id, entry_point="modo_sim.env.base_env:ModoPushTEnv", max_episode_steps=300,
                     kwargs={"xml_path": str(xml)})
    res = run_benchmark(args["world_model"], policies=args["policies"], bc_policies=args["bc_policies"],
                        expert_eps=args["expert_eps"], references=False, seeds=args["seeds"],
                        first_seed=args["first_seed"], horizon=args["horizon"], protocol=args["protocol"],
                        workers=1, bootstrap=0, batch=args["batch"], env_id=env_id,
                        start=args.get("start", 0), policy_xml=args.get("policy_xml"), split=args.get("split"))
    out = {"factor": factor, "k": k, "summary": {key: res["summary"].get(key) for key in
                                                  ("spearman", "mean_abs_gap", "mmrv", "world_model", "protocol")},
           "policies": {}}
    for r in res["policies"]:
        g = np.asarray(r["gt_final_coverage_per_seed"], float)
        w = np.asarray(r["wm_final_coverage_per_seed"], float)
        out["policies"][r["policy"]] = {"gt_success": float(np.mean(g >= SUCCESS_COVERAGE)),
                                        "wm_success": float(np.mean(w >= SUCCESS_COVERAGE)),
                                        "gt_coverage": float(g.mean()), "wm_coverage": float(w.mean()),
                                        "gt_final_coverage_per_seed": g.tolist(),
                                        "wm_final_coverage_per_seed": w.tolist()}
    print(f"{factor}={k:g}: " + "  ".join(f"{p} {v['gt_success']:.2f}/{v['wm_success']:.2f}"
                                          for p, v in out["policies"].items()), flush=True)
    return out


def _versions() -> dict:
    """Library versions and commit that produced the physics ground truth (MuJoCo builds can differ)."""
    import mujoco
    import torch

    from modo_sim.bench.fidelity import _git_commit

    return {"mujoco_version": mujoco.__version__, "torch_version": torch.__version__, "git_commit": _git_commit()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="As in modo_sim.bench.fidelity: wm.pt, oracle, ...")
    p.add_argument("--factor", choices=sorted(SCANS), action="append", required=True,
                   help="Physical parameter to scan; repeat for several.")
    p.add_argument("--values", type=float, nargs="*", default=None, help="Scale factors (default: built-in scan).")
    p.add_argument("--policies", type=Path, nargs="*", default=[])
    p.add_argument("--bc-policies", type=Path, nargs="*", default=[])
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--seeds", type=int, default=40)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--split", choices=["dev", "test"], default=None,
                   help="Start states: dev (from 200000, for tuning) or the locked test set (from 900000, for a paper "
                        "run; needs --log-test-use). Without it, --first-seed decides, as before.")
    p.add_argument("--log-test-use", default=None, help="Why the locked test start states are opened (logged).")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--protocol", default="v0.2")
    p.add_argument("--batch", action="store_true")
    p.add_argument("--delta", type=float, default=0.3, help="Minimum true success change of a boundary pair.")
    p.add_argument("--workers", type=int, default=1, help="Scan values evaluated in parallel processes.")
    p.add_argument("--start-step", type=int, default=0,
                   help="Hand over to the world model this many physics steps into each episode, so its context "
                        "frames show the block already moving under the scanned physics (0: at the start, when "
                        "the context frames are the same at every scan value).")
    p.add_argument("--planner-scene", choices=("task", "nominal"), default="task",
                   help="Scene the scripted expert plans on. 'task': the scanned scene (the expert then knows the "
                        "changed physics, also inside the world model); 'nominal': the unchanged scene, so the "
                        "policy is the same at every scan value and only the world changes.")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from modo_sim.bench.splits import resolve_first_seed

    a.first_seed = resolve_first_seed(a.split, a.first_seed, a.log_test_use, label=str(a.out), n_seeds=a.seeds)
    args = {"world_model": a.world_model, "policies": [str(x) for x in a.policies],
            "bc_policies": [str(x) for x in a.bc_policies], "expert_eps": a.expert_eps, "seeds": a.seeds,
            "first_seed": a.first_seed, "split": a.split, "horizon": a.horizon, "protocol": a.protocol,
            "batch": a.batch,
            "start": a.start_step, "policy_xml": str(DEFAULT_SCENE_PATH) if a.planner_scene == "nominal" else None}
    xml_dir = tempfile.mkdtemp(prefix="modo_boundary_")
    jobs = [(f, k, xml_dir, args) for f in a.factor for k in (a.values or SCANS[f])]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_suffix(".partial.json")
    points = json.loads(partial.read_text()) if partial.exists() else []
    done = {(q["factor"], q["k"]) for q in points}
    jobs = [j for j in jobs if (j[0], j[1]) not in done]

    def keep(q: dict) -> None:  # save after every scan value, so a time limit loses at most one value
        points.append(q)
        partial.write_text(json.dumps(points, indent=2))

    if a.workers > 1 and jobs:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for q in pool.imap_unordered(_run_value, jobs):
                keep(q)
    else:
        for j in jobs:
            keep(_run_value(j))

    result = {"world_model": a.world_model, "protocol": a.protocol, "seeds": a.seeds, "delta": a.delta,
              "start_step": a.start_step, "planner_scene": a.planner_scene, "first_seed": a.first_seed,
              **({"split": a.split} if a.split else {}), **_versions(),
              "command": " ".join(sys.argv), "points": points, "boundary": {}}
    for f in sorted({q["factor"] for q in points}):
        pts = sorted((q for q in points if q["factor"] == f), key=lambda q: q["k"])
        scans = {}
        per_policy = {}
        for pol in pts[0]["policies"]:
            g = [q["policies"][pol]["gt_success"] for q in pts]
            w = [q["policies"][pol]["wm_success"] for q in pts]
            scans[pol] = (g, w)
            per_policy[pol] = boundary_agreement(g, w, a.delta) | {"values": [q["k"] for q in pts],
                                                                    "gt_success": g, "wm_success": w}
        result["boundary"][f] = {"pooled": pooled_boundary(scans, a.delta), "per_policy": per_policy}
        print(f"{f}: {result['boundary'][f]['pooled']}", flush=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
