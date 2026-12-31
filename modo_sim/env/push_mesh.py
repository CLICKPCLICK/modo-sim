# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pushing tasks built from a mesh [EXPERIMENTAL]: Push-T with a lab's own object (for example a 3D scan).

:func:`build_task` turns an STL or OBJ file into a task folder::

    task.json      the task: mesh hash and scale, mass, friction, collision model, footprint, target, success rule
    scene.xml      Push-T's scene with the T replaced by the object and the target zone by its footprint
    *.stl          the object, recentred and in metres (plus one file per convex piece when it is decomposed)

:func:`register_mesh_task` registers the folder as ``ModoPushMesh-<name>-v0`` and :class:`ModoPushMeshEnv` runs it.

**Geometry.** The mesh is scaled to metres, moved so that its footprint's centre of area is the block origin, and
stood on the table (its lowest point 2 mm above the table top, like the T). Collision uses one of:

- ``"hull"``: the mesh itself. MuJoCo collides a mesh through its convex hull, so this is exact for a convex object.
- ``"pieces"``: convex pieces from CoACD (``pip install coacd``, optional), one MuJoCo mesh per piece.
- ``"footprint"``: the footprint's rectangles, extruded to the object's height. Built in, no extra package; exact
  for prisms (an object that is the same shape at every height), an approximation otherwise.

``collision="auto"`` (default) uses ``"hull"`` when the mesh is convex (its volume is at least 97% of its hull's),
otherwise ``"pieces"`` when CoACD is installed and ``"footprint"`` when it is not. The object is always drawn as the
mesh itself.

**Footprint.** The object's outline seen from above (the union of its triangles projected on the table), sampled on
a grid of ``resolution`` (default 5 mm, fitted so the outline's bounding box is a whole number of cells) and stored as
non-overlapping rectangles. The backend reads them as the block's boxes (``t_block_*``), so Push-T's coverage metric,
spawn clearance and scripted expert (``modo_sim.experts.PushTExpert``) work unchanged. Unless they are the collision
model they do not collide, have no mass and are not drawn.

**Physics.** ``mass`` (kg) is spread over the collision geometry by volume. Contact friction with the pusher is
``contact_friction`` (Push-T's 0.3). Table friction is modelled as in Push-T, by friction loss on the block's planar
joints: ``table_friction * mass * g`` on each slide, and on the yaw joint the same force times the footprint's mean
distance from its centre, times the ratio that gives the T exactly Push-T's values. ``table_friction`` defaults to
Push-T's ratio of slide friction loss to the T's weight (about 0.58), so a T-shaped mesh of the T's mass gets Push-T's
friction. Joint damping is Push-T's.

**Success.** The pose error to the target: ``is_success`` when the footprint centre is within
``success_position_tol`` (default 1.5 cm) of the target and the yaw error is within ``success_yaw_tol`` (default
10 degrees). The yaw error counts the footprint's rotational symmetry (a square footprint matches at every quarter
turn): :func:`symmetry_order` finds the largest ``k <= 8`` for which turning the footprint by ``360/k`` degrees keeps
at least 98% of its area in place. Coverage and IoU are reported as in Push-T.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

from modo_sim.bench.resume import write_json
from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

SCHEMA_VERSION = 1
GRAVITY = 9.81
LIFT = 0.002                     # m between the table top and the object's lowest point (the T's gap)
MAX_REACH = 0.15                 # m from the footprint centre to its furthest point (the T reaches 0.10)
CONVEX_RATIO = 0.97              # mesh volume / hull volume at or above which a mesh counts as convex
SYMMETRY_KEEP = 0.98             # area kept in place for a rotational symmetry
SYMMETRY_MAX = 8
COLLISIONS = ("auto", "hull", "pieces", "footprint")

# Push-T's T (modo_sim/physics/assets/push_t.xml): boxes (centre x, y, half x, y, half z), density, joint values.
_T_BOXES = ((0.0, 0.044, 0.09, 0.022, 0.020), (0.0, -0.044, 0.022, 0.066, 0.020))
_T_DENSITY = 800.0
_T_SLIDE_FRICTIONLOSS = 2.5
_T_YAW_FRICTIONLOSS = 0.08
_T_MASS = sum(_T_DENSITY * 8 * hx * hy * hz for _, _, hx, hy, hz in _T_BOXES)
PUSHT_TABLE_FRICTION = _T_SLIDE_FRICTIONLOSS / (_T_MASS * GRAVITY)
PUSHT_CONTACT_FRICTION = 0.3


# -- mesh files -------------------------------------------------------------------------------------------------------

def read_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and triangles (m, 3) of an STL (binary or ASCII) or OBJ file, in the file's units."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".stl":
        tri = _read_stl(path.read_bytes())
        verts, inv = np.unique(np.round(tri.reshape(-1, 3), 12), axis=0, return_inverse=True)
        faces = inv.reshape(-1, 3)
    elif suffix == ".obj":
        verts, faces = _read_obj(path.read_text(errors="replace"))
    else:
        raise ValueError(f"{path}: only .stl and .obj meshes are supported")
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    if len(faces) == 0:
        raise ValueError(f"{path}: the mesh has no triangles")
    return verts.astype(np.float64), faces.astype(np.int64)


def _read_stl(data: bytes) -> np.ndarray:
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(np.float64)
    text = data.decode("ascii", errors="replace")
    vals = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if not vals or len(vals) % 3:
        raise ValueError("not a valid STL file")
    return np.array(vals, dtype=np.float64).reshape(-1, 3, 3)


def _read_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))
    if not verts or not faces:
        raise ValueError("not a valid OBJ file (no vertices or faces)")
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def write_stl(path: str | Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary STL (normals from the winding)."""
    tri = np.asarray(verts, np.float64)[np.asarray(faces)]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tri
    Path(path).write_bytes(b"modo-sim mesh task".ljust(80, b" ") + struct.pack("<I", len(tri)) + rec.tobytes())


def mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume (divergence theorem; meaningful for a closed mesh)."""
    t = verts[faces]
    return float(abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)


def hull_of(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Vertices, outward triangles and volume of the convex hull."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(verts)
    faces = h.simplices.copy()
    centre = verts[h.vertices].mean(0)
    t = verts[faces]
    flip = np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t[:, 0] - centre) < 0
    faces[flip] = faces[flip][:, ::-1]
    used, inv = np.unique(faces, return_inverse=True)
    return verts[used], inv.reshape(-1, 3), float(h.volume)


# -- footprint --------------------------------------------------------------------------------------------------------

def footprint_grid(verts: np.ndarray, faces: np.ndarray, resolution: float = 0.005
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outline seen from above: ``(mask (ny, nx), x edges (nx+1,), y edges (ny+1,))``.

    The grid spans the xy bounding box with cells of at most ``resolution``; a cell is in the footprint when its centre
    is inside a triangle projected on the table.
    """
    lo, hi = verts[:, :2].min(0), verts[:, :2].max(0)
    n = np.maximum(1, np.ceil((hi - lo) / resolution - 1e-9)).astype(int)
    xe = np.linspace(lo[0], hi[0], n[0] + 1)
    ye = np.linspace(lo[1], hi[1], n[1] + 1)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    mask = np.zeros((n[1], n[0]), dtype=bool)
    tri = verts[faces][:, :, :2]
    a = tri[:, 0]
    e1, e2 = tri[:, 1] - a, tri[:, 2] - a
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    scale = max(float(np.max(hi - lo)), 1e-12)
    for k in np.nonzero(np.abs(det) > 1e-12 * scale * scale)[0]:
        bmin, bmax = tri[k].min(0), tri[k].max(0)
        i0, i1 = np.searchsorted(xc, bmin[0]), np.searchsorted(xc, bmax[0], side="right")
        j0, j1 = np.searchsorted(yc, bmin[1]), np.searchsorted(yc, bmax[1], side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        px, py = np.meshgrid(xc[i0:i1] - a[k, 0], yc[j0:j1] - a[k, 1])
        u = (px * e2[k, 1] - py * e2[k, 0]) / det[k]
        v = (py * e1[k, 0] - px * e1[k, 1]) / det[k]
        eps = 1e-9
        mask[j0:j1, i0:i1] |= (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
    return mask, xe, ye


def mask_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Non-overlapping rectangles ``(i0, i1, j0, j1)`` (columns, rows; end exclusive) that tile ``mask``.

    Each row is cut into runs; a run continues the rectangle above it when that rectangle has the same columns.
    """
    open_: dict[tuple[int, int], int] = {}
    out: list[tuple[int, int, int, int]] = []
    for j in range(mask.shape[0] + 1):
        runs: set[tuple[int, int]] = set()
        if j < mask.shape[0]:
            row = np.concatenate([[False], mask[j], [False]])
            edges = np.flatnonzero(row[1:] != row[:-1])
            runs = {(int(edges[k]), int(edges[k + 1])) for k in range(0, len(edges), 2)}
        for run in list(open_):
            if run not in runs:
                out.append((run[0], run[1], open_.pop(run), j))
        for run in runs:
            open_.setdefault(run, j)
    return sorted(out, key=lambda r: (r[2], r[0]))


def footprint_boxes(verts: np.ndarray, faces: np.ndarray, resolution: float = 0.005
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Footprint rectangles ``(n, 4)`` as ``(centre x, centre y, half x, half y)`` and the centre of area ``(2,)``."""
    mask, xe, ye = footprint_grid(verts, faces, resolution)
    if not mask.any():
        raise ValueError("the mesh has an empty footprint (is it flat and vertical?)")
    boxes = np.array([((xe[i0] + xe[i1]) / 2, (ye[j0] + ye[j1]) / 2, (xe[i1] - xe[i0]) / 2, (ye[j1] - ye[j0]) / 2)
                      for i0, i1, j0, j1 in mask_rectangles(mask)])
    area = 4 * boxes[:, 2] * boxes[:, 3]
    centre = (boxes[:, :2] * area[:, None]).sum(0) / area.sum()
    return boxes, centre


def _split_single(boxes: np.ndarray) -> np.ndarray:
    """The backend needs at least two boxes (``t_block_bar`` and ``t_block_stem``): halve a single box."""
    if len(boxes) > 1:
        return boxes
    cx, cy, hx, hy = boxes[0]
    if hx >= hy:
        return np.array([[cx - hx / 2, cy, hx / 2, hy], [cx + hx / 2, cy, hx / 2, hy]])
    return np.array([[cx, cy - hy / 2, hx, hy / 2], [cx, cy + hy / 2, hx, hy / 2]])


def _box_points(boxes: np.ndarray, spacing: float = 0.002) -> np.ndarray:
    pts = []
    for cx, cy, hx, hy in boxes:
        nx, ny = max(1, int(round(2 * hx / spacing))), max(1, int(round(2 * hy / spacing)))
        gx, gy = np.meshgrid(cx - hx + (np.arange(nx) + 0.5) * 2 * hx / nx, cy - hy + (np.arange(ny) + 0.5) * 2 * hy / ny)
        pts.append(np.stack([gx.ravel(), gy.ravel()], 1))
    return np.concatenate(pts)


def _inside(boxes: np.ndarray, pts: np.ndarray, margin: float = 1e-9) -> np.ndarray:
    out = np.zeros(len(pts), bool)
    for cx, cy, hx, hy in boxes:
        out |= (np.abs(pts[:, 0] - cx) <= hx + margin) & (np.abs(pts[:, 1] - cy) <= hy + margin)
    return out


def symmetry_order(boxes: np.ndarray, keep: float = SYMMETRY_KEEP, max_order: int = SYMMETRY_MAX,
                   tolerance: float = 0.003) -> int:
    """Largest ``k <= max_order`` such that turning the footprint (about its centre, the origin) by ``2*pi/k`` keeps at
    least ``keep`` of its area inside it (points within ``tolerance`` of the outline count, for grid steps)."""
    pts = _box_points(boxes)
    for k in range(max_order, 1, -1):
        th = 2 * np.pi / k
        rot = pts @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        if float(np.mean(_inside(boxes, rot, tolerance))) >= keep:
            return k
    return 1


def mean_radius(boxes: np.ndarray) -> float:
    """Mean distance of the footprint's area from its centre (the origin)."""
    return float(np.mean(np.linalg.norm(_box_points(boxes), axis=1)))


def _pusht_yaw_ratio() -> float:
    t = np.array([[x, y, hx, hy] for x, y, hx, hy, _ in _T_BOXES])
    area = 4 * t[:, 2] * t[:, 3]
    t[:, :2] -= (t[:, :2] * area[:, None]).sum(0) / area.sum()
    return _T_YAW_FRICTIONLOSS / (_T_SLIDE_FRICTIONLOSS * mean_radius(t))


def symmetric_yaw_error(yaw: float, target_yaw: float, order: int) -> float:
    """Smallest absolute yaw difference over the footprint's ``order`` symmetric turns (radians)."""
    period = 2 * np.pi / max(1, int(order))
    d = float(np.mod(yaw - target_yaw + period / 2, period) - period / 2)
    return abs(d)


# -- building a task --------------------------------------------------------------------------------------------------

def _decompose_coacd(verts: np.ndarray, faces: np.ndarray, threshold: float) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        import coacd  # optional
    except ImportError as exc:
        raise ImportError("collision='pieces' needs CoACD: pip install coacd (or use collision='footprint')") from exc

    if hasattr(coacd, "set_log_level"):
        coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(verts, faces), threshold=threshold, seed=0)
    return [(np.asarray(v, np.float64), np.asarray(f, np.int64)) for v, f in parts]


def _coacd_available() -> bool:
    try:
        import coacd  # noqa: F401
    except ImportError:
        return False
    return True


def _f(x: float) -> str:
    return f"{float(x):.6f}"


def build_task(mesh: str | Path, out: str | Path, *, name: str | None = None, scale: float = 1.0,
               mass: float = 0.2, table_friction: float | None = None,
               contact_friction: float = PUSHT_CONTACT_FRICTION, target: tuple[float, float, float] = (0.0, 0.0, 0.0),
               collision: str = "auto", resolution: float = 0.005, coacd_threshold: float = 0.05,
               success_position_tol: float = 0.015, success_yaw_tol: float = math.radians(10.0)) -> Path:
    """Build a task folder from ``mesh`` (STL or OBJ) and return the path of its ``task.json``.

    ``scale`` converts the file's units to metres (0.001 for millimetres). ``target`` is the goal pose ``(x, y, yaw)``
    of the footprint centre in metres and radians (default: Push-T's, the table centre). See the module docstring for
    the collision models, friction and success rule.
    """
    mesh = Path(mesh)
    out = Path(out)
    if collision not in COLLISIONS:
        raise ValueError(f"collision must be one of {COLLISIONS}, got {collision!r}")
    if not (scale > 0 and mass > 0 and contact_friction >= 0 and resolution > 0):
        raise ValueError("scale, mass and resolution must be positive and contact_friction non-negative")
    mu = PUSHT_TABLE_FRICTION if table_friction is None else float(table_friction)
    if mu < 0:
        raise ValueError("table_friction must be non-negative")
    name = name or re.sub(r"[^A-Za-z0-9]+", "", mesh.stem.title()) or "Object"
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name):
        raise ValueError(f"task name must be letters and digits, starting with a letter: {name!r}")

    verts, faces = read_mesh(mesh)
    verts = verts * float(scale)
    extent = float(np.max(verts[:, :2].max(0) - verts[:, :2].min(0)))
    if extent > 2 * MAX_REACH:     # checked before the footprint grid, which grows with the size
        raise ValueError(f"the object is {extent:.3f} m across; Push-T's table allows at most {2 * MAX_REACH} m "
                         "(check scale: 0.001 for a file in millimetres)")
    boxes, centre = footprint_boxes(verts, faces, resolution)
    verts = verts - np.array([centre[0], centre[1], verts[:, 2].min()])
    boxes[:, :2] -= centre
    height = float(verts[:, 2].max())
    if height <= 0:
        raise ValueError("the mesh has no height")
    corners = np.abs(boxes[:, :2]) + boxes[:, 2:]
    reach = float(np.max(np.hypot(corners[:, 0], corners[:, 1])))
    if reach > MAX_REACH:
        raise ValueError(f"the object reaches {reach:.3f} m from its centre; Push-T's table allows at most "
                         f"{MAX_REACH} m (check scale: 0.001 for a file in millimetres)")

    hull_v, hull_f, hull_vol = hull_of(verts)
    vol = mesh_volume(verts, faces)
    convex_ratio = vol / hull_vol if hull_vol > 0 else 0.0
    mode = collision
    if mode == "auto":
        mode = "hull" if convex_ratio >= CONVEX_RATIO else ("pieces" if _coacd_available() else "footprint")

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("piece_*.stl"):
        old.unlink()
    write_stl(out / "object.stl", verts, faces)
    boxes = _split_single(boxes)
    names = ["t_block_bar", "t_block_stem"] + [f"t_block_c{i}" for i in range(2, len(boxes))]

    lines: list[str] = []
    assets = ['    <mesh name="object" file="object.stl"/>']
    hide = 'group="3" contype="0" conaffinity="0" mass="0"'
    fr = f'friction="{_f(contact_friction)} 0.005 0.0001"'
    if mode == "hull":
        lines.append(f'      <geom name="object" type="mesh" mesh="object" mass="{_f(mass)}" {fr} '
                     f'material="t_block_mat" contype="1" conaffinity="1"/>')
        pieces_info: list[float] = [hull_vol]
    else:
        lines.append('      <geom name="object" type="mesh" mesh="object" material="t_block_mat" '
                     'contype="0" conaffinity="0" mass="0"/>')
    if mode == "pieces":
        parts = _decompose_coacd(verts, faces, coacd_threshold)
        vols = []
        for i, (pv, pf) in enumerate(parts):
            pv2, pf2, pvol = hull_of(pv)
            write_stl(out / f"piece_{i}.stl", pv2, pf2)
            vols.append(pvol)
        for i, pvol in enumerate(vols):
            assets.append(f'    <mesh name="piece_{i}" file="piece_{i}.stl"/>')
            lines.append(f'      <geom name="object_piece_{i}" type="mesh" mesh="piece_{i}" '
                         f'mass="{_f(mass * pvol / sum(vols))}" {fr} group="3" contype="1" conaffinity="1"/>')
        pieces_info = vols
    area = 4 * boxes[:, 2] * boxes[:, 3]
    for nm, (cx, cy, hx, hy), a in zip(names, boxes, area):
        geom = f'name="{nm}" type="box" pos="{_f(cx)} {_f(cy)} {_f(height / 2)}" size="{_f(hx)} {_f(hy)} {_f(height / 2)}"'
        if mode == "footprint":
            lines.append(f'      <geom {geom} mass="{_f(mass * a / area.sum())}" {fr} group="3" '
                         f'contype="1" conaffinity="1"/>')
        else:
            lines.append(f'      <geom {geom} {hide}/>')
    if mode == "footprint":
        pieces_info = [float(a * height) for a in area]
    targets = [f'      <geom name="target_c{i}" type="box" pos="{_f(cx)} {_f(cy)} 0.001" size="{_f(hx)} {_f(hy)} 0.001" '
               f'material="target_mat" contype="0" conaffinity="0"/>' for i, (cx, cy, hx, hy) in enumerate(boxes)]

    slide = mu * mass * GRAVITY
    yaw_loss = slide * mean_radius(boxes) * _pusht_yaw_ratio()
    xml = DEFAULT_SCENE_PATH.read_text()
    xml, n1 = re.subn(r'      <geom name="t_block_bar".*?\n      <geom name="t_block_stem"[^\n]*', "\n".join(lines),
                      xml, flags=re.S)
    xml, n2 = re.subn(r'      <geom name="target_bar".*?\n      <geom name="target_stem"[^\n]*', "\n".join(targets),
                      xml, flags=re.S)
    xml, n3 = re.subn(r'<body name="t_block" pos="0 0 0.022">', f'<body name="t_block" pos="0 0 {_f(LIFT)}">', xml)
    xml, n4 = re.subn(r'<body name="target_t" mocap="true" pos="0 0 0">',
                      f'<body name="target_t" mocap="true" pos="{_f(target[0])} {_f(target[1])} 0" '
                      f'euler="0 0 {_f(target[2])}">', xml)
    xml, n5 = re.subn(r'(<joint name="t_[xy]" [^>]*frictionloss=")2.5(")', rf"\g<1>{_f(slide)}\g<2>", xml)
    xml, n6 = re.subn(r'(<joint name="t_yaw" [^>]*frictionloss=")0.08(")', rf"\g<1>{_f(yaw_loss)}\g<2>", xml)
    xml, n7 = re.subn(r"  <asset>\n", "  <asset>\n" + "\n".join(assets) + "\n", xml, count=1)
    if (n1, n2, n3, n4, n5, n6, n7) != (1, 1, 1, 1, 2, 1, 1):
        raise RuntimeError("the Push-T scene no longer has the expected block, target and joints")
    xml = xml.replace('<mujoco model="modo_push_t">', f'<mujoco model="modo_push_mesh_{name}">')
    (out / "scene.xml").write_text(xml)

    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "env_id": f"ModoPushMesh-{name}-v0",
        "mesh": {"source": mesh.name, "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(), "scale": float(scale),
                 "vertices": int(len(verts)), "triangles": int(len(faces))},
        "collision": mode,
        "collision_volumes_m3": [float(v) for v in pieces_info],
        "convex_ratio": float(convex_ratio),
        "height_m": height,
        "mass_kg": float(mass),
        "table_friction": mu,
        "contact_friction": float(contact_friction),
        "joint_frictionloss": {"slide_n": slide, "yaw_nm": yaw_loss},
        "footprint": {"resolution_m": float(resolution), "area_m2": float(area.sum()), "reach_m": reach,
                      "symmetry_order": symmetry_order(boxes),
                      "boxes": [[float(x) for x in b] for b in boxes]},
        "target": [float(t) for t in target],
        "success": {"position_tol_m": float(success_position_tol), "yaw_tol_rad": float(success_yaw_tol)},
        "scene": "scene.xml",
    }
    return write_json(out / "task.json", spec, indent=2, newline=True)


def load_task(task: str | Path) -> tuple[dict[str, Any], Path]:
    """The task spec and its folder, from a task folder or its ``task.json``."""
    path = Path(task)
    if path.is_dir():
        path = path / "task.json"
    spec = json.loads(path.read_text())
    if spec.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported mesh task schema {spec.get('schema_version')}")
    return spec, path.parent


# -- environment ------------------------------------------------------------------------------------------------------

class ModoPushMeshEnv(ModoPushTEnv):
    """Push-T with an object built from a mesh by :func:`build_task`; success by pose error. [EXPERIMENTAL]"""

    def __init__(self, task: str | Path, **kwargs: Any) -> None:
        if "xml_path" in kwargs:
            raise ValueError("ModoPushMesh builds its scene from the task folder; xml_path is not accepted")
        self.task_spec, folder = load_task(task)
        success = self.task_spec["success"]
        self.success_position_tol = float(success["position_tol_m"])
        self.success_yaw_tol = float(success["yaw_tol_rad"])
        self.symmetry_order = int(self.task_spec["footprint"]["symmetry_order"])
        super().__init__(xml_path=str(folder / self.task_spec["scene"]), **kwargs)

    def pose_error(self) -> tuple[float, float]:
        """``(position error m, yaw error rad)`` of the object to the target, the yaw counting its symmetry."""
        t_xy, t_yaw, _ = self.backend.get_t_block_state()
        g_xy, g_yaw = self.backend.get_target_pose()
        return float(np.linalg.norm(t_xy - g_xy)), symmetric_yaw_error(t_yaw, g_yaw, self.symmetry_order)

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        reward, coverage_success, info = super()._compute_metrics_and_reward()
        pos_err, yaw_err = self.pose_error()
        is_success = pos_err <= self.success_position_tol and yaw_err <= self.success_yaw_tol
        reward += self.goal_bonus * (float(is_success) - float(coverage_success))
        info.update(is_success=bool(is_success), position_error=pos_err, yaw_error=yaw_err,
                    mesh_task=self.task_spec["name"])
        return float(reward), bool(is_success), info


def register_mesh_task(task: str | Path, env_id: str | None = None, max_episode_steps: int = 300) -> str:
    """Register the task as a Gymnasium id (default ``ModoPushMesh-<name>-v0``) and return the id."""
    import gymnasium as gym

    spec, folder = load_task(task)
    env_id = env_id or spec["env_id"]
    if env_id in gym.registry:
        old = gym.registry[env_id].kwargs.get("task")
        if old is not None and Path(old).resolve() == (folder / "task.json").resolve():
            return env_id
        raise ValueError(f"{env_id} is already registered for another task")
    gym.register(id=env_id, entry_point="modo_sim.env.push_mesh:ModoPushMeshEnv",
                 max_episode_steps=int(max_episode_steps), kwargs={"task": str(folder / "task.json")})
    return env_id


def box_mesh(size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """A closed box mesh with sides ``size``, corner at the origin (for tests and examples)."""
    sx, sy, sz = size
    v = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], np.float64)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return v, f



__all__ = ["ModoPushMeshEnv", "PUSHT_TABLE_FRICTION", "box_mesh", "build_task", "footprint_boxes", "footprint_grid",
           "load_task", "mask_rectangles", "mesh_volume", "read_mesh", "register_mesh_task", "symmetric_yaw_error",
           "symmetry_order", "write_stl"]
