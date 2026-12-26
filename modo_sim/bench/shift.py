# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physics-shift variants of Push-T for ``modo-eval --shift`` (issue #127).

Each variant changes one physical parameter of the Push-T scene and leaves every pixel the same at rest, as
in ``benchmarks/dynamics_shift.py``:

* ``slippery``: the block's joint friction loss and damping scaled by 0.3;
* ``sticky``: the same scaled by 3;
* ``heavy``: the block's density scaled by 3.

``register_shift(name)`` writes the variant scene to a cache folder and registers it as a Gymnasium task
(``ModoPushTShift<Name>-v0``). Physics, the scripted planners and the physics oracle then use the shifted scene,
while a learned world model stays as it was trained, so the score shows how a model trained on nominal physics
ranks policies under shift. The nominal task is never touched.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

T_JOINTS = ("t_x", "t_y", "t_yaw")
T_GEOMS = ("t_block_bar", "t_block_stem")
SHIFTS = {
    "slippery": "block friction loss and damping x0.3",
    "sticky": "block friction loss and damping x3",
    "heavy": "block density x3",
}


def _scale_attr(xml: str, names, attr: str, k: float, tag: str = "joint") -> str:
    def repl(m: re.Match) -> str:
        el = m.group(0)
        if not any(f'name="{n}"' in el for n in names):
            return el
        return re.sub(rf'{attr}="([\d.eE+-]+)"', lambda v: f'{attr}="{float(v.group(1)) * k:.6g}"', el)
    return re.sub(rf"<{tag}\b[^>]*/>", repl, xml)


def shift_xml(base: str, name: str) -> str:
    """The Push-T scene text with one physical change."""
    if name in ("slippery", "sticky"):
        k = 0.3 if name == "slippery" else 3.0
        return _scale_attr(_scale_attr(base, T_JOINTS, "frictionloss", k), T_JOINTS, "damping", k)
    if name == "heavy":
        return _scale_attr(base, T_GEOMS, "density", 3.0, tag="geom")
    raise ValueError(f"unknown shift {name!r}; choose from {sorted(SHIFTS)}")


def shift_env_id(name: str) -> str:
    return f"ModoPushTShift{name.capitalize()}-v0"


def cache_dir() -> Path:
    root = os.environ.get("MODO_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "modo-sim")
    path = Path(root) / "shift_scenes"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        path = Path(tempfile.gettempdir()) / "modo-sim-shift-scenes"
        path.mkdir(parents=True, exist_ok=True)
    return path


def register_shift(name: str) -> str:
    """Write the variant scene and register it; returns the Gymnasium id. Idempotent."""
    from gymnasium.envs.registration import register, registry

    base = DEFAULT_SCENE_PATH.read_text(encoding="utf-8")
    text = shift_xml(base, name)
    if text == base:
        raise RuntimeError(f"shift {name!r} changed nothing in {DEFAULT_SCENE_PATH.name}")
    xml = cache_dir() / f"push_t_{name}.xml"
    if not xml.exists() or xml.read_text(encoding="utf-8") != text:
        xml.write_text(text, encoding="utf-8")
    env_id = shift_env_id(name)
    if env_id not in registry:
        register(id=env_id, entry_point="modo_sim.env.base_env:ModoPushTEnv", max_episode_steps=300,
                 kwargs={"xml_path": str(xml)})
    return env_id


__all__ = ["SHIFTS", "register_shift", "shift_env_id", "shift_xml"]
