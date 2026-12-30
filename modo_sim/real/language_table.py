# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Language-Table real pushes as :class:`RealEpisode` (issue #411).

Language-Table (Lynch et al., "Interactive Language: Talking to Robots in Real Time", 2022) holds over 400,000
real episodes of an xArm whose cylindrical end effector moves in a plane and pushes blocks on a table. Its 2-D
delta action is close to Push-T's. Each RLDS step has ``observation/effector_translation`` (2-D end-effector
position), ``observation/effector_target_translation``, ``observation/rgb`` and ``observation/instruction`` and
the ``action`` (2-D). The **real** data has no block poses, only images, so what a state model can be scored on
here is the end effector's own motion under the actions: how the commanded deltas turn into motion on real
hardware, with its lag and limits.

Two ways in, neither needing TensorFlow inside Modo:

* :func:`from_steps` takes the steps of one episode as dictionaries (as ``tfds`` gives them after
  ``tfds.as_numpy``); :func:`export_rlds_shard` shows the few lines that write a shard to ``.npz`` files.
* :func:`load_npz_folder` reads such files (``effector_translation`` (T, 2), ``action`` (T, 2)).

Licence: as given by the source; Open X-Embodiment lists Language-Table under CC BY 4.0. Check the dataset card
before redistributing any part of it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from modo_sim.real.records import RealEpisode

SOURCE = "language-table-real"
LICENCE = "CC BY 4.0 (as listed by Open X-Embodiment; check the dataset card)"
CITATION = "Lynch et al., Interactive Language: Talking to Robots in Real Time, IEEE RA-L 2023 (arXiv 2210.06407)"
DATA_DIRECTORY = "gs://gresearch/robotics/language_table/0.0.1/"

__all__ = ["CITATION", "DATA_DIRECTORY", "LICENCE", "SOURCE", "effector_arrays", "export_rlds_shard", "from_steps",
           "load_npz_folder"]


def _make(ee: np.ndarray, act: np.ndarray, episode_id: str, metadata: dict[str, Any] | None = None) -> RealEpisode:
    ee = np.asarray(ee, np.float32).reshape(-1, 2)
    act = np.asarray(act, np.float32).reshape(-1, 2)
    if len(ee) != len(act) or len(ee) < 2:
        raise ValueError(f"episode {episode_id}: {len(ee)} positions and {len(act)} actions; need equal and >= 2")
    return RealEpisode(episode_id=episode_id, source=SOURCE, robot="xArm6, planar cylindrical end effector",
                       task="language-table-push", licence=LICENCE, citation=CITATION, actions=act,
                       observations={"effector_translation": ee}, start_state={"effector": ee[0].tolist()},
                       rate_hz=10.0, metadata=dict(metadata or {}))


def from_steps(steps: Iterable[Mapping[str, Any]], episode_id: str) -> RealEpisode:
    """One episode from its RLDS steps (``observation`` dicts with ``effector_translation``, and ``action``)."""
    ee, act = [], []
    for s in steps:
        ee.append(np.asarray(s["observation"]["effector_translation"], np.float32))
        act.append(np.asarray(s["action"], np.float32))
    return _make(np.array(ee), np.array(act), episode_id)


def load_npz_folder(folder: str | Path, limit: int | None = None) -> list[RealEpisode]:
    files = sorted(Path(folder).glob("*.npz"))[:limit]
    if not files:
        raise FileNotFoundError(f"no .npz episodes under {folder}")
    out = []
    for p in files:
        with np.load(p) as z:
            if "effector_translation" not in z.files or "action" not in z.files:
                raise ValueError(f"{p}: needs arrays 'effector_translation' and 'action' (has {z.files})")
            out.append(_make(z["effector_translation"], z["action"], p.stem, {"file": p.name}))
    return out


def effector_arrays(ep: RealEpisode) -> tuple[np.ndarray, np.ndarray]:
    return ep.observations["effector_translation"].astype(np.float64), ep.actions.astype(np.float64)


def export_rlds_shard(out: str | Path, split: str = "train[:200]",
                      data_directory: str = DATA_DIRECTORY) -> int:  # pragma: no cover - needs TensorFlow
    """Write the episodes of ``split`` as ``.npz`` files (needs ``tensorflow`` and ``tensorflow_datasets``)."""
    import tensorflow_datasets as tfds

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ds = tfds.builder_from_directory(data_directory).as_dataset(split=split)
    n = 0
    for i, ep in enumerate(tfds.as_numpy(ds)):
        steps = list(ep["steps"])
        np.savez_compressed(out / f"episode_{i:06d}.npz",
                            effector_translation=np.array([s["observation"]["effector_translation"] for s in steps]),
                            action=np.array([s["action"] for s in steps]))
        n += 1
    return n
