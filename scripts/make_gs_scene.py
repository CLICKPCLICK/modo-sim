"""Write the procedural 3D Gaussian Splatting scene of a Modo task to a standard 3DGS .ply.

    python scripts/make_gs_scene.py --env-id ModoPushT-v0 --out research/scenes/push_t.ply

The file uses the usual 3DGS fields (x, y, z, f_dc_*, opacity, scale_*, rot_*) plus an integer
``body`` field; body names and static poses are stored as header comments. Load it with
``gym.make(env_id, render_backend="3dgs", renderer_kwargs={"scene_path": "research/scenes/push_t.ply"})``,
or replace it with a trained splat scene in the same layout.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modo_sim.env import scene_path
from modo_sim.physics.mujoco_backend import MujocoBackend
from modo_sim.render.gs_renderer import procedural_scene, write_ply


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--spacing", type=float, default=0.006, help="Gaussian spacing on each face, metres")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    backend = MujocoBackend(xml_path=scene_path(a.env_id))
    backend.reset(seed=0)
    scene = procedural_scene(backend, a.spacing)
    write_ply(scene, a.out)
    print(f"wrote {a.out}: {len(scene)} Gaussians, bodies {scene.body_names}")


if __name__ == "__main__":
    main()
