# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushShape-v0 [EXPERIMENTAL]: Push-T with a generated polyomino block, one shape per ``shape_seed``.

``gym.make("ModoPushShape-v0", shape_seed=k)`` builds a connected polyomino of 4 to 6 square cells (5 cm each) from
``k``: a random walk adds cells next to the shape until it has its size, also drawn from ``k``. The block and the
target are the same shape, centred on the shape's centre of area, with Push-T's thickness, density and friction. The
scene is Push-T's with the T's two boxes replaced by one box per cell (named ``t_block_bar``, ``t_block_stem``,
``t_block_c2``, ... so the backend reads every cell for coverage); it is written once per shape to
``$MODO_CACHE/shapes`` (default ``~/.cache/modo-sim/shapes``).

Everything else is Push-T's: the 11-number state, actions, reset, reward and coverage success rule. The scripted
expert (``modo_sim.experts.PushTExpert``) reads the block's boxes from the backend, so it plans for any shape without
change. Shape generalisation studies train on some shape seeds and test on others.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

CELL = 0.05                 # m, side of one square cell
MIN_CELLS, MAX_CELLS = 4, 6
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def polyomino(shape_seed: int) -> list[tuple[int, int]]:
    """Cells (column, row) of the connected polyomino for ``shape_seed``, sorted, shifted to start at column and row 0."""
    rng = np.random.default_rng([int(shape_seed), 168])
    n = int(rng.integers(MIN_CELLS, MAX_CELLS + 1))
    cells = {(0, 0)}
    while len(cells) < n:
        frontier = sorted({(x + dx, y + dy) for x, y in cells for dx, dy in NEIGHBOURS} - cells)
        cells.add(frontier[int(rng.integers(len(frontier)))])
    x0 = min(x for x, _ in cells)
    y0 = min(y for _, y in cells)
    return sorted((x - x0, y - y0) for x, y in cells)


def cell_centres(cells: list[tuple[int, int]]) -> np.ndarray:
    """Cell centres (n, 2) in metres in the block frame, whose origin is the shape's centre of area."""
    c = np.array(cells, float) * CELL
    return c - c.mean(0)


def _geom_names(n: int) -> list[str]:
    return ["t_block_bar", "t_block_stem"] + [f"t_block_c{i}" for i in range(2, n)]


def scene_xml(shape_seed: int) -> str:
    """The MJCF scene for ``shape_seed``: Push-T's, with the block and the target made of the polyomino's cells."""
    src = DEFAULT_SCENE_PATH.read_text()
    centres = cell_centres(polyomino(shape_seed))
    h = CELL / 2
    block = "\n".join(
        f'      <geom name="{name}" type="box" pos="{x:.6f} {y:.6f} 0" size="{h} {h} 0.020" density="800" '
        f'friction="0.3 0.005 0.0001" material="t_block_mat" contype="1" conaffinity="1"/>'
        for name, (x, y) in zip(_geom_names(len(centres)), centres))
    target = "\n".join(
        f'      <geom name="target_c{i}" type="box" pos="{x:.6f} {y:.6f} 0.001" size="{h} {h} 0.001" '
        f'material="target_mat" contype="0" conaffinity="0"/>' for i, (x, y) in enumerate(centres))
    out, n_block = re.subn(r'      <geom name="t_block_bar".*?\n      <geom name="t_block_stem"[^\n]*', block, src,
                           flags=re.S)
    out, n_target = re.subn(r'      <geom name="target_bar".*?\n      <geom name="target_stem"[^\n]*', target, out,
                            flags=re.S)
    if n_block != 1 or n_target != 1:
        raise RuntimeError("the Push-T scene no longer has the expected block and target geoms")
    return out.replace('<mujoco model="modo_push_t">', f'<mujoco model="modo_push_shape_{int(shape_seed)}">')


def scene_file(shape_seed: int, cache: str | Path | None = None) -> Path:
    """Write (once) and return the scene file for ``shape_seed``."""
    xml = scene_xml(shape_seed)
    folder = Path(cache or Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim")) / "shapes")
    path = folder / f"shape_{int(shape_seed)}_{hashlib.sha256(xml.encode()).hexdigest()[:10]}.xml"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(xml)
        os.replace(tmp, path)
    return path


class ModoPushShapeEnv(ModoPushTEnv):
    """Push-T with the polyomino block of ``shape_seed``. [EXPERIMENTAL]"""

    def __init__(self, shape_seed: int = 0, shape_cache: str | Path | None = None, **kwargs: Any) -> None:
        if "xml_path" in kwargs:
            raise ValueError("ModoPushShape-v0 builds its own scene from shape_seed; xml_path is not accepted")
        self.shape_seed = int(shape_seed)
        self.cells = polyomino(self.shape_seed)
        super().__init__(xml_path=str(scene_file(self.shape_seed, shape_cache)), **kwargs)

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        reward, done, info = super()._compute_metrics_and_reward()
        info["shape_seed"] = self.shape_seed
        return reward, done, info


__all__ = ["CELL", "ModoPushShapeEnv", "cell_centres", "polyomino", "scene_file", "scene_xml"]
