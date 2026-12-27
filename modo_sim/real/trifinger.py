# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TriFinger cube-push datasets (MPI-IS) as :class:`~modo_sim.real.records.RealEpisode` records.

The TriFinger RL Datasets (Gürtler et al., ICLR 2023; DOI 10.17617/3.DXZ7TL, CC BY 4.0) hold real and
simulated episodes of a three-fingered robot pushing a cube to a goal position on the table, collected with
policies of different skill. Each dataset is a Zarr store (LMDB) with D4RL-style flat arrays: ``observations``
(steps x 97), ``actions`` (steps x 9, joint torques), ``rewards`` and ``timeouts`` (True at the last step of
each episode). Control runs at 50 Hz and a push episode is 750 steps.

    pip install "modo-sim[trifinger]"
    python -c "from modo_sim.real import trifinger as tf, write_episodes; \\
               write_episodes('records/trifinger_push_real_expert', \\
               tf.load_zarr('~/.trifinger_rl_datasets/trifinger-cube-push-real-expert-v0.zarr', \\
                            'trifinger-cube-push-real-expert-v0'))"

Reading a store needs ``zarr<3`` and ``lmdb`` (the ``trifinger`` extra); splitting, decoding and converting
arrays that are already in memory (:func:`to_episodes`) need neither. The 97-D layout is the gymnasium
flattening of the push environment's observation dictionary, whose keys are sorted at every level
(``trifinger_rl_datasets/sim_env.py``, version 1.0.3; push uses difficulty 1 with keypoint observations), so
the goal is the cube position only and an episode succeeds when the cube ends within 2 cm of it.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from modo_sim.real.records import RealEpisode

LICENCE = "CC BY 4.0"
CITATION = ("Gürtler, Blaes, Kolev, Widmaier, Wuthrich, Bauer, Schölkopf and Martius, Benchmarking Offline "
            "Reinforcement Learning on Real-Robot Hardware, ICLR 2023; TriFinger RL Datasets, Edmond, "
            "doi:10.17617/3.DXZ7TL")
RATE_HZ = 50.0
EPISODE_LENGTH = 750
SUCCESS_DISTANCE_M = 0.02      # has_achieved() in sim_env.py: position only for the push task

PUSH_DATASETS = tuple(f"trifinger-cube-push-{src}-{kind}-v0" for src in ("real", "sim")
                      for kind in ("expert", "weak-n-expert", "half-expert", "mixed"))

# (name, shape) in flattening order; sizes add up to 97.
PUSH_LAYOUT: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("achieved_goal/object_position", (3,)),
    ("action", (9,)),
    ("camera_observation/confidence", (1,)),
    ("camera_observation/delay", (1,)),
    ("camera_observation/object_keypoints", (8, 3)),
    ("camera_observation/object_orientation", (4,)),
    ("camera_observation/object_position", (3,)),
    ("desired_goal/object_position", (3,)),
    ("robot_observation/fingertip_force", (3,)),
    ("robot_observation/fingertip_position", (3, 3)),
    ("robot_observation/fingertip_velocity", (3, 3)),
    ("robot_observation/position", (9,)),
    ("robot_observation/robot_id", (1,)),
    ("robot_observation/torque", (9,)),
    ("robot_observation/velocity", (9,)),
)


def _slices() -> dict[str, tuple[slice, tuple[int, ...]]]:
    out, k = {}, 0
    for name, shape in PUSH_LAYOUT:
        n = int(np.prod(shape))
        out[name] = (slice(k, k + n), shape)
        k += n
    return out


PUSH_SLICES = _slices()
OBS_DIM = sum(int(np.prod(s)) for _, s in PUSH_LAYOUT)
ACTION_DIM = 9


def decode(observations: np.ndarray) -> dict[str, np.ndarray]:
    """Named fields of flat push observations, ``(..., 97)`` -> ``{name: (..., *shape)}``.

    Keypoints are the cube's 8 corners (x, y, z in metres), orientation a quaternion, fingertip positions
    and velocities one row per finger.
    """
    obs = np.asarray(observations)
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"push observations have {OBS_DIM} values per step, got {obs.shape[-1]}")
    lead = obs.shape[:-1]
    return {name: obs[..., sl].reshape(*lead, *shape) for name, (sl, shape) in PUSH_SLICES.items()}


def goal_distance(observations: np.ndarray) -> np.ndarray:
    """Distance (m) between the cube's achieved and desired position, per step."""
    d = decode(observations)
    return np.linalg.norm(d["achieved_goal/object_position"] - d["desired_goal/object_position"], axis=-1)


def episode_bounds(timeouts: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """``[start, end)`` of every episode that ends with a timeout, and the number of trailing steps that do not."""
    t = np.asarray(timeouts).astype(bool).ravel()
    ends = np.nonzero(t)[0] + 1
    starts = np.concatenate([[0], ends[:-1]]).astype(int)
    bounds = [(int(a), int(b)) for a, b in zip(starts, ends)]
    tail = int(len(t) - (ends[-1] if len(ends) else 0))
    return bounds, tail


def to_episodes(data: Mapping[str, Any], dataset: str, first_step: int = 0,
                success_distance: float = SUCCESS_DISTANCE_M) -> list[RealEpisode]:
    """Episodes of flat dataset arrays (``observations``, ``actions``, ``timeouts`` and optionally ``rewards``).

    Episodes end where ``timeouts`` is True; steps after the last timeout (an episode cut by a range) are
    dropped. Each record keeps the flat observations as ``obs`` (steps x 97, as stored) and the rewards as
    ``reward``; its start state is the first step's cube position, goal and joint positions, its
    ``final_pose`` the last step's cube position and orientation quaternion (7 values), and ``success``
    whether the cube ends within ``success_distance`` of the goal. ``score`` is left empty: the push task has
    no coverage; the final distance is in ``metadata["final_goal_distance_m"]``. ``first_step`` is the index
    of ``data``'s first row in the whole dataset, so record ids stay stable when a range is read.
    """
    obs, act = np.asarray(data["observations"]), np.asarray(data["actions"])
    to = np.asarray(data["timeouts"])
    if not (len(obs) == len(act) == len(to)):
        raise ValueError(f"observations, actions and timeouts must have one row per step "
                         f"(got {len(obs)}, {len(act)}, {len(to)})")
    if act.ndim != 2 or act.shape[1] != ACTION_DIM:
        raise ValueError(f"actions must be (steps, {ACTION_DIM}), got {act.shape}")
    rew = np.asarray(data["rewards"]) if "rewards" in data else None
    real = "-real-" in dataset
    bounds, tail = episode_bounds(to)
    out = []
    for k, (a, b) in enumerate(bounds):
        o = obs[a:b]
        d0, d1 = decode(o[0]), decode(o[-1])
        dist = float(goal_distance(o[-1]))
        streams = {"obs": o}
        if rew is not None:
            streams["reward"] = rew[a:b]
        out.append(RealEpisode(
            episode_id=f"{dataset}/{first_step + a:09d}", source=dataset,
            robot="trifinger-pro" if real else "trifinger-pro (simulated)", task="cube-push",
            licence=LICENCE, citation=CITATION,
            start_state={"object_position": d0["camera_observation/object_position"].tolist(),
                         "goal_position": d0["desired_goal/object_position"].tolist(),
                         "joint_position": d0["robot_observation/position"].tolist()},
            actions=act[a:b], observations=streams, success=dist < success_distance,
            final_pose=[*d1["camera_observation/object_position"].tolist(),
                        *d1["camera_observation/object_orientation"].tolist()],
            rate_hz=RATE_HZ,
            metadata={"dataset": dataset, "real_robot": real, "episode_index_in_range": k,
                      "first_step": first_step + a, "steps": b - a, "final_goal_distance_m": dist,
                      "return": float(rew[a:b].sum()) if rew is not None else None,
                      "obs_layout": "trifinger_rl_datasets 1.0.3 push, 97-D flat (modo_sim.real.trifinger.PUSH_LAYOUT)",
                      "dropped_trailing_steps": tail if k == len(bounds) - 1 else 0}))
    return out


def read_zarr(path: str | Path, rng: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    """The flat arrays of a downloaded dataset store (``<name>.zarr``), optionally rows ``rng[0]:rng[1]``.

    Needs ``zarr<3`` and ``lmdb`` (``pip install "modo-sim[trifinger]"``). Values are returned as stored,
    without the clipping ``trifinger_rl_datasets`` applies by default.
    """
    try:
        import zarr
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise ImportError('reading TriFinger datasets needs the extra: pip install "modo-sim[trifinger]"') from e
    if not hasattr(zarr, "LMDBStore"):
        raise ImportError("TriFinger datasets are LMDB Zarr stores, which need zarr<3 (zarr.LMDBStore)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)   # zarr 2 marks LMDBStore as going away in zarr 3
        store = zarr.LMDBStore(str(Path(path).expanduser()), readonly=True)
    try:
        root = zarr.open(store=store, mode="r")
        sl = slice(*rng) if rng is not None else slice(None)
        return {k: np.asarray(root[k][sl]) for k in ("observations", "actions", "rewards", "timeouts")}
    finally:
        store.close()


def load_zarr(path: str | Path, dataset: str, rng: tuple[int, int] | None = None) -> list[RealEpisode]:
    """Episodes of a downloaded dataset store; ``dataset`` is its name, e.g. ``trifinger-cube-push-real-expert-v0``."""
    if dataset not in PUSH_DATASETS:
        raise ValueError(f"{dataset!r} is not a push dataset without images; known: {', '.join(PUSH_DATASETS)}")
    return to_episodes(read_zarr(path, rng), dataset, first_step=rng[0] if rng else 0)
