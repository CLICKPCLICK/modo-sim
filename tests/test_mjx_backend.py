# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] MJX backend prototype (modo_sim/physics/mjx_backend.py, issue #265); skipped without the extra."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_change_without_the_extra():
    """Importing the package and the CPU backend never imports JAX."""
    code = "import sys, modo_sim, modo_sim.physics.mujoco_backend, modo_sim.env; print('jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_scene_swap_is_a_sphere_of_the_same_size():
    import mujoco

    from modo_sim.physics.mjx_backend import mjx_spec

    m = mjx_spec().compile()
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
    assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_size[g][0] == pytest.approx(0.022)
    cap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pusher_cap")             # visual only: unchanged
    assert m.geom_type[cap] == mujoco.mjtGeom.mjGEOM_CYLINDER


def test_mjx_matches_cpu_mujoco_on_the_same_scene():
    pytest.importorskip("jax")
    pytest.importorskip("mujoco.mjx")
    code = (
        "import json, jax; jax.config.update('jax_enable_x64', True)\n"
        "from modo_sim.physics.mjx_backend import compare\n"
        "print(json.dumps([compare(p, seeds=(0, 1), steps=30) for p in ('hold', 'random', 'chase')]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=1800)
    assert out.returncode == 0, out.stderr[-2000:]
    res = {r["policy"]: r["max_abs_diff"] for r in json.loads(out.stdout.strip().splitlines()[-1])}
    for pol in ("hold", "random"):                     # no block contact in these episodes: identical
        assert max(res[pol].values()) < 1e-9, res[pol]
    chase = res["chase"]                               # contact: small drift (documented in the module)
    assert max(chase["t_x"], chase["t_y"]) < 0.02 and chase["t_yaw"] < 0.2, chase
