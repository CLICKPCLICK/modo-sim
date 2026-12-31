# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real noise floor of a single push (issue #408): repeat spread on hardware vs in MuJoCo.

Per-episode verdicts have a ceiling because pushing is chaotic. The MIT MCube push dataset's
``repeated_trajectory`` subset repeats single straight pushes many times, so it measures that spread on a real
robot (``modo_sim.real.mit_push``). This script compares it with the same pushes in MuJoCo:

- **real**: spread of the object's final pose (relative to its start) over the repeats of each nominal push;
- **sim, replayed**: every real repeat's own tip path replayed against the object's recorded start pose, so the
  spread comes only from how the robot's paths differ;
- **sim, nominal + noise**: the first repeat's tip path replayed ``--sim-repeats`` times with Gaussian noise of
  ``--noise-mm`` on the tip path (0 gives MuJoCo's own spread, which is 0 for a deterministic simulator).

Geometry: a flat box of ``--size`` (m) and ``--mass`` (kg) sliding in the plane (two slide joints and a hinge, as in
Modo's push tasks) and a cylinder pusher of ``--tip-radius`` (m) that follows the path kinematically. Check the
object dimensions against the dataset's shape description before a full run.

    python benchmarks/push_noise_floor.py --data pnpushdata/repeated_trajectory --size 0.09 0.09 --out floor.json

No result of this script is committed; the full run is done separately with the downloaded data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.real.mit_push import load_folder, relative_final_pose, spread  # noqa: E402

TIMESTEP = 0.002


def scene_xml(size: Sequence[float], mass: float, tip_radius: float, friction: float,
              footprint: Sequence[Sequence[float]] | None = None) -> str:
    """The push scene. With ``footprint`` (a convex polygon of (x, y) vertices in m, about the object centre) the
    object is that polygon extruded 2 cm high; otherwise a box of ``size``."""
    hx, hy = size[0] / 2, size[1] / 2
    asset, geom = "", f'type="box" size="{hx} {hy} 0.01"'
    if footprint is not None:
        pts = [(float(x), float(y)) for x, y in footprint]
        if len(pts) < 3:
            raise ValueError("a footprint needs at least 3 vertices")
        verts = " ".join(f"{x} {y} {z}" for z in (-0.01, 0.01) for x, y in pts)
        asset = f'<asset><mesh name="obj" vertex="{verts}"/></asset>'
        geom = 'type="mesh" mesh="obj"'
    return f"""<mujoco>
  <option timestep="{TIMESTEP}" gravity="0 0 -9.81"/>
  {asset}
  <worldbody>
    <geom type="plane" size="1 1 0.01" friction="{friction} 0.005 0.0001"/>
    <body name="obj" pos="0 0 0.011">
      <joint name="ox" type="slide" axis="1 0 0" damping="0.5"/>
      <joint name="oy" type="slide" axis="0 1 0" damping="0.5"/>
      <joint name="oth" type="hinge" axis="0 0 1" damping="0.002"/>
      <geom {geom} mass="{mass}" friction="{friction} 0.005 0.0001"/>
    </body>
    <body name="tip" mocap="true" pos="0.5 0.5 0.011">
      <geom type="cylinder" size="{tip_radius} 0.01" friction="{friction} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""


class PushSim:
    """Replays a tip path (rows of t, x, y, theta, robot frame) against an object at a start pose."""

    def __init__(self, size: Sequence[float] = (0.09, 0.09), mass: float = 0.8, tip_radius: float = 0.00476,
                 friction: float = 0.25, footprint: Sequence[Sequence[float]] | None = None) -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(scene_xml(size, mass, tip_radius, friction, footprint))
        self.data = mujoco.MjData(self.model)

    def replay(self, obj_start: Sequence[float], tip_path: np.ndarray) -> list[float]:
        """Final object pose relative to its start, ``[dx, dy, dtheta]``."""
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        x0, y0, th0 = (float(v) for v in obj_start)
        d.qpos[:3] = [x0, y0, th0]
        t = tip_path[:, 0] - tip_path[0, 0]
        n = max(1, int(np.ceil(t[-1] / TIMESTEP)))
        ts = np.arange(n + 1) * TIMESTEP
        xs, ys = np.interp(ts, t, tip_path[:, 1]), np.interp(ts, t, tip_path[:, 2])
        poses = [[0.0, x0, y0, th0]]
        for k in range(n + 1):
            d.mocap_pos[0][:2] = [xs[k], ys[k]]
            mj.mj_step(m, d)
        poses.append([ts[-1], float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])])
        return relative_final_pose(np.asarray(poses))


def _spread(poses: list[list[float]]) -> dict[str, float]:
    p = np.asarray(poses)
    mean = p.mean(0)
    dist = np.hypot(p[:, 0] - mean[0], p[:, 1] - mean[1])
    dth = np.abs(np.arctan2(np.sin(p[:, 2] - mean[2]), np.cos(p[:, 2] - mean[2])))
    return {"repeats": len(p), "pos_mm_median": float(np.median(dist) * 1000),
            "yaw_deg_median": float(np.degrees(np.median(dth))), "mean_displacement_mm": float(np.hypot(*mean[:2]) * 1000)}


def run(episodes: list, sim: PushSim, noise_mm: Sequence[float] = (0.0, 0.5, 1.0), sim_repeats: int = 20,
        seed: int = 0) -> dict[str, Any]:
    real = spread(episodes)
    groups: dict[str, list] = {}
    for e in episodes:
        groups.setdefault(e.policy_id, []).append(e)
    rng = np.random.default_rng(seed)
    pushes: dict[str, Any] = {}
    for key, eps in groups.items():
        if len(eps) < 2:
            continue
        replayed = [sim.replay(e.observations["obj_pose"][0, 1:4], e.observations["tip_pose"]) for e in eps]
        row: dict[str, Any] = {"real": real["nominal_pushes"][key], "sim_replayed": _spread(replayed)}
        base = eps[0]
        for sd in noise_mm:
            out = []
            for _ in range(sim_repeats):
                path = base.observations["tip_pose"].astype(np.float64).copy()
                path[:, 1:3] += rng.normal(0.0, sd / 1000.0, size=2)   # one offset of the whole path per repeat
                out.append(sim.replay(base.observations["obj_pose"][0, 1:4], path))
            row[f"sim_nominal_noise_{sd:g}mm"] = _spread(out)
        pushes[key] = row
    return {"real_groups": real["groups"], "pushes": pushes, "noise_mm": list(noise_mm), "sim_repeats": sim_repeats}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="folder of repeated push files (.json or .h5)")
    p.add_argument("--size", type=float, nargs=2, default=[0.09, 0.09], help="object size x, y (m)")
    p.add_argument("--mass", type=float, default=0.8)
    p.add_argument("--tip-radius", type=float, default=0.00476)
    p.add_argument("--friction", type=float, default=0.25)
    p.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--sim-repeats", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("push_noise_floor.json"))
    a = p.parse_args(argv)
    res = run(load_folder(a.data), PushSim(a.size, a.mass, a.tip_radius, a.friction), a.noise_mm, a.sim_repeats)
    res["settings"] = {"size": a.size, "mass": a.mass, "tip_radius": a.tip_radius, "friction": a.friction}
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, r in res["pushes"].items():
        print(f"{k}: real {r['real']['pos_mm_median']:.2f} mm, sim replayed {r['sim_replayed']['pos_mm_median']:.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
