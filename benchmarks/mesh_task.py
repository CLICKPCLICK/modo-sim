# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Build a pushing task from a mesh and check it with the scripted expert (issue #458). [EXPERIMENTAL]

    # a box of 10 x 5 x 4 cm as an example mesh
    python benchmarks/mesh_task.py example --out box_10x5x4cm.stl
    # the task folder: scene, recentred mesh and task.json (a file in millimetres needs --scale 0.001)
    python benchmarks/mesh_task.py build box_10x5x4cm.stl --out tasks/box --mass 0.2 --target 0 0 0
    # the scripted expert on the task: success rate over episodes, written to tasks/box/check.json
    python benchmarks/mesh_task.py check tasks/box --episodes 20

``check`` keeps each finished episode in ``check.json`` and skips it when run again, so an interrupted run resumes.
In Python: ``modo_sim.env.push_mesh.register_mesh_task("tasks/box")`` registers ``ModoPushMesh-<name>-v0``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modo_sim.bench.resume import write_json  # noqa: E402
from modo_sim.env.push_mesh import (  # noqa: E402
    COLLISIONS,
    box_mesh,
    build_task,
    load_task,
    register_mesh_task,
    write_stl,
)

EXAMPLE_SIZE = (0.10, 0.05, 0.04)   # m


def check(task: str | Path, episodes: int = 20, seed: int = 200000, out: str | Path | None = None) -> dict:
    """Run the scripted expert for ``episodes`` episodes (seeds ``seed``...) and return the success rate."""
    import gymnasium as gym

    from modo_sim.experts import PushTExpert

    spec, folder = load_task(task)
    out = Path(out) if out is not None else folder / "check.json"
    done: dict[str, dict] = {}
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("task") == spec["name"] and old.get("mesh_sha256") == spec["mesh"]["sha256"]:
            done = {str(e["seed"]): e for e in old.get("episodes", [])}
    env = gym.make(register_mesh_task(folder), obs_mode="state")
    backend = env.unwrapped.backend
    rows = []
    for s in range(seed, seed + int(episodes)):
        if str(s) in done:
            rows.append(done[str(s)])
            continue
        obs, _ = env.reset(seed=s)
        expert = PushTExpert(backend)
        expert.reset()
        steps, info = 0, {}
        for steps in range(1, 10**6):
            obs, _, term, trunc, info = env.step(expert(obs))
            if term or trunc:
                break
        rows.append({"seed": s, "success": bool(info["is_success"]), "steps": steps,
                     "position_error": float(info["position_error"]), "yaw_error": float(info["yaw_error"])})
        result = _summary(spec, rows)
        write_json(out, result)
    env.close()
    result = _summary(spec, rows)
    write_json(out, result)
    return result


def _summary(spec: dict, rows: list[dict]) -> dict:
    return {"task": spec["name"], "mesh_sha256": spec["mesh"]["sha256"], "expert": "PushTExpert",
            "episodes": rows, "n": len(rows), "success_rate": sum(r["success"] for r in rows) / max(1, len(rows))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("example", help="write a 10 x 5 x 4 cm box as an STL in metres")
    ex.add_argument("--out", required=True)
    b = sub.add_parser("build", help="build a task folder from an STL or OBJ mesh")
    b.add_argument("mesh")
    b.add_argument("--out", required=True)
    b.add_argument("--name", default=None, help="letters and digits; default from the file name")
    b.add_argument("--scale", type=float, default=1.0, help="file units to metres (0.001 for millimetres)")
    b.add_argument("--mass", type=float, default=0.2, help="kg")
    b.add_argument("--table-friction", type=float, default=None, help="default: Push-T's (about 0.58)")
    b.add_argument("--contact-friction", type=float, default=0.3)
    b.add_argument("--target", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW"))
    b.add_argument("--collision", choices=COLLISIONS, default="auto")
    b.add_argument("--resolution", type=float, default=0.005, help="footprint grid, m")
    b.add_argument("--position-tol", type=float, default=0.015, help="success: m")
    b.add_argument("--yaw-tol-deg", type=float, default=10.0, help="success: degrees")
    c = sub.add_parser("check", help="success rate of the scripted expert on a task")
    c.add_argument("task")
    c.add_argument("--episodes", type=int, default=20)
    c.add_argument("--seed", type=int, default=200000)
    c.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "example":
        write_stl(args.out, *box_mesh(EXAMPLE_SIZE))
        print(f"wrote {args.out}")
    elif args.cmd == "build":
        path = build_task(args.mesh, args.out, name=args.name, scale=args.scale, mass=args.mass,
                          table_friction=args.table_friction, contact_friction=args.contact_friction,
                          target=tuple(args.target), collision=args.collision, resolution=args.resolution,
                          success_position_tol=args.position_tol, success_yaw_tol=math.radians(args.yaw_tol_deg))
        spec, _ = load_task(path)
        print(f"wrote {path}: {spec['env_id']}, collision {spec['collision']}, "
              f"{len(spec['footprint']['boxes'])} footprint boxes, symmetry order {spec['footprint']['symmetry_order']}")
    else:
        r = check(args.task, args.episodes, args.seed, args.out)
        print(f"{r['task']}: expert success {sum(e['success'] for e in r['episodes'])}/{r['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
