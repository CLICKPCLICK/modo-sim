# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Loader for the MIT MCube planar push dataset, and the spread of repeated pushes (issue #408).

The dataset (Yu, Bauza, Fazeli and Rodriguez, "More than a Million Ways to Be Pushed", IROS 2016; CC BY-NC-SA 4.0
on MIT DSpace) records straight pushes of a circular pusher against flat objects on several surfaces, with
time-stamped poses of the pusher tip (``tip_pose``) and the object (``obj_pose``) and the contact wrench
(``ft_wrench``). Each pose row is ``[t (s), x (m), y (m), theta (rad)]`` in the robot frame; the three streams are not
synchronised. Its ``repeated_trajectory`` subset repeats single pushes many times, which measures how much the
outcome of one nominal push varies on real hardware: the noise floor for any per-episode verdict.

The data is **not redistributed** here: download it from the dataset page and point the loader at the folder.
Files are ``.json`` (read with the standard library) or ``.h5`` (needs ``h5py``). The file name carries the push
settings as ``key=value`` pairs, e.g. ``motion_surface=plywood_shape=rect1_a=0_v=20_i=1.000_s=0.700_t=-0.349``;
every pair except the repetition counter (``rep``, by default) defines the nominal push, so files that differ only
in it are repeats of one push.

    from modo_sim.real.mit_push import load_folder, spread
    eps = load_folder("pnpushdata/repeated_trajectory")
    print(spread(eps))
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np

from modo_sim.real.records import RealEpisode

SOURCE = "mit-mcube-push"
LICENCE = "CC BY-NC-SA 4.0 (not redistributed)"
CITATION = ("Yu, Bauza, Fazeli and Rodriguez, More than a Million Ways to Be Pushed: A High-Fidelity Experimental "
            "Dataset of Planar Pushing, IROS 2016")
PAIR = re.compile(r"([A-Za-z]+)=([^_=]+(?:_(?![A-Za-z]+=)[^_=]+)*)")
REPEAT_KEYS = ("rep",)

__all__ = ["CITATION", "LICENCE", "SOURCE", "load_file", "load_folder", "parse_name", "relative_final_pose", "spread"]


def parse_name(stem: str) -> dict[str, str]:
    """``key=value`` pairs of a file name (without extension)."""
    return {k: v for k, v in PAIR.findall(stem)}


def _read(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".json":
        doc = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as e:   # pragma: no cover - optional dependency
            raise ImportError(f"{path}: reading .h5 files needs h5py (pip install h5py), or use the .json files") from e
        with h5py.File(path, "r") as f:
            doc = {k: np.asarray(f[k]) for k in f.keys()}
    else:
        raise ValueError(f"{path}: expected a .json or .h5 push file")
    out = {}
    for key in ("tip_pose", "obj_pose"):
        if key not in doc:
            raise ValueError(f"{path}: no {key!r} (keys: {sorted(doc)})")
        a = np.asarray(doc[key], np.float64)
        if a.ndim != 2 or a.shape[1] < 4 or len(a) < 2:
            raise ValueError(f"{path}: {key} must be rows of [t, x, y, theta], got shape {a.shape}")
        out[key] = a[:, :4]
    return out


def relative_final_pose(obj_pose: np.ndarray) -> list[float]:
    """Object's final pose in the frame of its start pose: ``[dx, dy, dtheta]`` (m, m, rad)."""
    x0, y0, th0 = obj_pose[0, 1:4]
    x1, y1, th1 = obj_pose[-1, 1:4]
    c, s = math.cos(-th0), math.sin(-th0)
    dx, dy = x1 - x0, y1 - y0
    dth = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
    return [c * dx - s * dy, s * dx + c * dy, dth]


def load_file(path: str | Path, repeat_keys: Sequence[str] = REPEAT_KEYS) -> RealEpisode:
    path = Path(path)
    arr = _read(path)
    pairs = parse_name(path.stem)
    nominal = "_".join(f"{k}={v}" for k, v in pairs.items() if k not in repeat_keys) or path.stem
    return RealEpisode(
        episode_id=path.stem, source=SOURCE, robot="ABB IRB 120 with a circular pusher", task="planar-push",
        licence=LICENCE, citation=CITATION, policy_id=nominal, start_state_id=nominal,
        start_state={"object": arr["obj_pose"][0, 1:4].tolist(), "tip": arr["tip_pose"][0, 1:4].tolist()},
        observations={"tip_pose": arr["tip_pose"].astype(np.float32), "obj_pose": arr["obj_pose"].astype(np.float32)},
        final_pose=relative_final_pose(arr["obj_pose"]), metadata={"file": path.name, "settings": pairs})


def load_folder(folder: str | Path, repeat_keys: Sequence[str] = REPEAT_KEYS) -> list[RealEpisode]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix in (".json", ".h5", ".hdf5"))
    if not files:
        raise FileNotFoundError(f"no .json or .h5 push files under {folder}")
    return [load_file(p, repeat_keys) for p in files]


def _group_spread(poses: np.ndarray) -> dict[str, float]:
    mean = poses.mean(0)
    d = np.hypot(poses[:, 0] - mean[0], poses[:, 1] - mean[1])
    dth = np.abs(np.arctan2(np.sin(poses[:, 2] - mean[2]), np.cos(poses[:, 2] - mean[2])))
    return {"repeats": int(len(poses)), "pos_mm_median": float(np.median(d) * 1000),
            "pos_mm_std": float(np.sqrt(np.mean(d ** 2)) * 1000), "yaw_deg_median": float(np.degrees(np.median(dth))),
            "mean_displacement_mm": float(np.hypot(mean[0], mean[1]) * 1000)}


def spread(episodes: Iterable[RealEpisode], by: Sequence[str] = ("surface", "shape")) -> dict[str, Any]:
    """Spread of the final relative pose over repeats of each nominal push, and its median per ``by`` group."""
    groups: dict[str, list[list[float]]] = {}
    meta: dict[str, dict[str, str]] = {}
    for e in episodes:
        if e.final_pose is None or e.policy_id is None:
            continue
        groups.setdefault(e.policy_id, []).append(e.final_pose)
        meta[e.policy_id] = e.metadata.get("settings", {})
    pushes = {k: _group_spread(np.asarray(v)) for k, v in groups.items() if len(v) > 1}
    by_group: dict[str, list[dict[str, float]]] = {}
    for k, s in pushes.items():
        key = "/".join(f"{b}={meta[k].get(b, '?')}" for b in by)
        by_group.setdefault(key, []).append(s)
    summary = {g: {"pushes": len(v), "pos_mm_median": float(np.median([s["pos_mm_median"] for s in v])),
                   "yaw_deg_median": float(np.median([s["yaw_deg_median"] for s in v]))}
               for g, v in sorted(by_group.items())}
    return {"nominal_pushes": pushes, "by": list(by), "groups": summary}
