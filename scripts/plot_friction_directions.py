# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How far the T block slides when it is launched in different directions.

The push tasks give the block friction per joint (``frictionloss`` on ``t_x``, ``t_y`` and ``t_yaw`` in
``modo_sim/physics/assets/push_t.xml``); the block sits 2 mm above the table and never touches it. Joint friction acts
on each axis separately, so a block launched diagonally is braked on both axes at once and stops sooner
than one launched along an axis. This script measures that: the block starts at the centre with zero yaw
and the same speed in every direction, the pusher is parked in a corner, and the script records where the
block comes to rest.

    python scripts/plot_friction_directions.py                       # figure in docs/assets/
    python scripts/plot_friction_directions.py --speed 0.4 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "modo_sim" / "physics" / "assets" / "push_t.xml"


def slide(model: mujoco.MjModel, angle_deg: float, speed: float, max_time: float = 3.0) -> dict:
    """Launch the block at ``speed`` (m/s) towards ``angle_deg`` and return where it stops."""
    data = mujoco.MjData(model)
    jx, jy, jyaw = (model.joint(n) for n in ("t_x", "t_y", "t_yaw"))
    px, py = model.joint("pusher_x"), model.joint("pusher_y")
    data.qpos[px.qposadr[0]], data.qpos[py.qposadr[0]] = -0.30, -0.30
    data.ctrl[:] = [-0.30, -0.30]
    a = math.radians(angle_deg)
    data.qvel[jx.dofadr[0]] = speed * math.cos(a)
    data.qvel[jy.dofadr[0]] = speed * math.sin(a)
    mujoco.mj_forward(model, data)
    steps = int(max_time / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
        v = math.hypot(data.qvel[jx.dofadr[0]], data.qvel[jy.dofadr[0]])
        if v < 1e-4:
            break
    x, y = float(data.qpos[jx.qposadr[0]]), float(data.qpos[jy.qposadr[0]])
    return {
        "angle_deg": angle_deg,
        "distance_m": math.hypot(x, y),
        "end_x_m": x,
        "end_y_m": y,
        "end_yaw_deg": math.degrees(float(data.qpos[jyaw.qposadr[0]])),
        "stop_time_s": float(data.time),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--speed", type=float, default=0.3, help="launch speed in m/s")
    p.add_argument("--step", type=float, default=15.0, help="angle step in degrees")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "friction_directions.png")
    p.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    a = p.parse_args()

    model = mujoco.MjModel.from_xml_path(str(XML))
    angles = np.arange(0.0, 360.0, a.step)
    rows = [slide(model, float(t), a.speed) for t in angles]
    for r in rows:
        print(f"{r['angle_deg']:6.1f} deg  {100 * r['distance_m']:5.2f} cm  yaw {r['end_yaw_deg']:6.2f} deg")
    d = np.array([r["distance_m"] for r in rows])
    axis = d[np.isin(angles % 90, [0.0])].mean()
    diag = d[np.isin(angles % 90, [45.0])].mean() if np.any(angles % 90 == 45.0) else float("nan")
    print(f"along an axis {100 * axis:.2f} cm, diagonal {100 * diag:.2f} cm, ratio {diag / axis:.2f}")

    if a.json:
        a.json.write_text(json.dumps({"speed_m_s": a.speed, "rows": rows}, indent=1) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    ax.plot(angles, 100 * d, marker="o", color="#2b6cb0", lw=1.5)
    for k in (45, 135, 225, 315):
        ax.axvline(k, color="#cbd5e0", lw=0.8, zorder=0)
    ax.set_xlabel("launch direction (degrees, 0 = +x)")
    ax.set_ylabel("sliding distance (cm)")
    ax.set_xticks(range(0, 361, 45))
    ax.set_title(f"T block launched at {a.speed:g} m/s: diagonal pushes stop sooner", fontsize=10)
    ax.grid(axis="y", color="#edf2f7")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
