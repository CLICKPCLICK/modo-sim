# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Loader for Omnipush (Bauza et al., IROS 2019): 250 pushes of each of 250 objects (issue #410).

Omnipush (CC BY-NC-SA 4.0) is **not redistributed**: this module is code only, and users download the data from
the dataset page. Objects are built from a central piece and four magnetic sides, some carrying extra weights,
so the dataset varies shape and mass layout one part at a time. Each push file holds time-stamped poses of the
pusher tip and the object, read here like the MIT push dataset (``tip_pose`` and ``obj_pose`` rows of
``[t, x, y, theta]``; ``object_pose`` is accepted as a synonym); ``.json`` with the standard library, ``.h5`` with
``h5py``. The object of a file is the name of the folder that holds it; a *family* is any grouping of objects
(shape, mass layout, surface), given by a function or a JSON map ``{object: family}``.

Verify the key names against the downloaded files before a full run: the loader refuses a file without them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from modo_sim.real.mit_push import relative_final_pose
from modo_sim.real.records import RealEpisode

SOURCE = "omnipush"
LICENCE = "CC BY-NC-SA 4.0 (not redistributed)"
CITATION = ("Bauza, Alet, Lin, Lozano-Pérez, Kaelbling, Isola and Rodriguez, Omnipush: accurate, diverse, "
            "real-world dataset of pushing dynamics with RGB-D video, IROS 2019")
SYNONYMS = {"obj_pose": ("obj_pose", "object_pose"), "tip_pose": ("tip_pose", "pusher_pose")}

__all__ = ["CITATION", "LICENCE", "SOURCE", "family_map", "load_folder", "load_push"]


def _read(path: Path) -> dict:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as e:   # pragma: no cover - optional dependency
            raise ImportError(f"{path}: reading .h5 files needs h5py (pip install h5py)") from e
        with h5py.File(path, "r") as f:
            return {k: np.asarray(f[k]) for k in f.keys()}
    raise ValueError(f"{path}: expected a .json or .h5 push file")


def load_push(path: str | Path, family: str | None = None) -> RealEpisode:
    path = Path(path)
    doc = _read(path)
    arr = {}
    for key, names in SYNONYMS.items():
        hit = next((n for n in names if n in doc), None)
        if hit is None:
            raise ValueError(f"{path}: none of {names} (keys: {sorted(doc)})")
        a = np.asarray(doc[hit], np.float64)
        if a.ndim != 2 or a.shape[1] < 4 or len(a) < 2:
            raise ValueError(f"{path}: {hit} must be rows of [t, x, y, theta], got shape {a.shape}")
        arr[key] = a[:, :4]
    obj = path.parent.name
    return RealEpisode(
        episode_id=f"{obj}/{path.stem}", source=SOURCE, robot="ABB IRB 120 with a circular pusher", task="planar-push",
        licence=LICENCE, citation=CITATION, policy_id=obj, start_state={"object": arr["obj_pose"][0, 1:4].tolist()},
        observations={"tip_pose": arr["tip_pose"].astype(np.float32), "obj_pose": arr["obj_pose"].astype(np.float32)},
        final_pose=relative_final_pose(arr["obj_pose"]),
        metadata={"file": path.name, "object": obj, "family": family if family is not None else obj})


def family_map(path: str | Path) -> dict[str, str]:
    """A JSON map ``{object: family}``."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not all(isinstance(v, str) for v in doc.values()):
        raise ValueError(f"{path}: expected a JSON object mapping each object to a family name")
    return doc


def load_folder(folder: str | Path, family: Mapping[str, str] | Callable[[str], str] | None = None,
                max_per_object: int | None = None) -> list[RealEpisode]:
    """Every push under ``folder`` (one sub-folder per object); ``family`` maps an object to its family."""
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix in (".json", ".h5", ".hdf5"))
    if not files:
        raise FileNotFoundError(f"no .json or .h5 push files under {folder}")
    out: list[RealEpisode] = []
    seen: dict[str, int] = {}
    for p in files:
        obj = p.parent.name
        seen[obj] = seen.get(obj, 0) + 1
        if max_per_object is not None and seen[obj] > max_per_object:
            continue
        fam = family(obj) if callable(family) else (family.get(obj, obj) if family is not None else None)
        out.append(load_push(p, fam))
    return out
