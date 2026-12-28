# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""One record format for real robot episodes, whatever dataset or robot they come from.

Every real source (a public dataset, a logged policy-ranking study, a home recording) is converted into a list
of :class:`RealEpisode` and stored as a *record set*: a folder with one compressed ``.npz`` file of arrays per
episode and an ``index.json`` that holds everything else::

    records/
      index.json                {"schema_version": 1, "format": "modo-real-episodes", "episodes": [...]}
      episodes/<file>.npz       "actions" and one "obs/<name>" array per observation stream

Each index entry carries the episode's metadata (source, robot, task, policy, start state, outcome, licence,
citation), the name and SHA-256 of its ``.npz`` file and the shape of every array, so :func:`read_episodes`
can refuse a record set whose files were changed or swapped. The full schema is documented in
``docs/benchmark/real.md``.

Two converters turn what the repository already has into records:

* :func:`from_track` reads the real Push-T track file (``real_pusht_track.npz`` of
  ``scripts/real2sim/dynamics/export_track.py``) and gives one episode per dataset episode;
  :func:`to_track_arrays` rebuilds the per-frame arrays from those episodes.
* :func:`from_real_result` reads a result document with real ground truth (``modo_sim.bench.real_results``)
  and gives one episode per (policy, start pose); :func:`to_real_outcomes` regroups them into the per-policy
  real outcomes that ``real_results.build`` takes.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

SCHEMA_VERSION = 1
FORMAT = "modo-real-episodes"
INDEX_NAME = "index.json"
EPISODE_DIR = "episodes"
OBS_PREFIX = "obs/"

COLUMBIA_PUSHT = "lerobot/columbia_cairlab_pusht_real"
COLUMBIA_LICENCE = "CC BY 4.0"
COLUMBIA_CITATION = ("Chi et al., Diffusion Policy: Visuomotor Policy Learning via Action Diffusion, RSS 2023; "
                     "Open X-Embodiment Collaboration, columbia_cairlab_pusht_real")


@dataclass
class RealEpisode:
    """One real episode: who recorded it, what was done, what was seen and how it ended.

    ``actions`` is a ``(steps, action_dim)`` array (empty, shape ``(0, 0)``, when the source logs outcomes
    only); ``observations`` maps a stream name to an array whose first axis is time. ``start_state`` holds
    named vectors of the state at the first step (for Push-T: the T pose and the pusher position), and
    ``start_state_id`` names a start state shared by several episodes (a logged start pose). The outcome is
    ``success`` (a pass or fail flag), ``final_pose`` (the object's pose at the end) and ``score`` (for
    Push-T: final coverage of the goal, in [0, 1]); any of them may be ``None`` when the source does not give
    it. ``metadata`` keeps everything else of the source record (file names, operator, notes) as JSON.
    """

    episode_id: str
    source: str
    robot: str
    task: str
    licence: str
    citation: str
    policy_id: str | None = None
    start_state_id: str | None = None
    start_state: dict[str, list[float]] = field(default_factory=dict)
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    observations: dict[str, np.ndarray] = field(default_factory=dict)
    success: bool | None = None
    final_pose: list[float] | None = None
    score: float | None = None
    rate_hz: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.actions = np.asarray(self.actions)
        if self.actions.ndim != 2:
            raise ValueError(f"{self.episode_id}: actions must be 2-D (steps, action_dim), "
                             f"got shape {self.actions.shape}")
        self.observations = {str(k): np.asarray(v) for k, v in self.observations.items()}
        self.start_state = {str(k): [float(x) for x in np.ravel(v)] for k, v in self.start_state.items()}
        if self.final_pose is not None:
            self.final_pose = [float(x) for x in np.ravel(self.final_pose)]
        if self.score is not None:
            self.score = float(self.score)
        if self.success is not None:
            self.success = bool(self.success)
        if self.rate_hz is not None:
            self.rate_hz = float(self.rate_hz)

    @property
    def steps(self) -> int:
        """Number of actions (0 for an outcome-only record)."""
        return int(self.actions.shape[0])

    def meta(self) -> dict[str, Any]:
        """Everything except the arrays, as the JSON object stored in ``index.json``."""
        return {"episode_id": self.episode_id, "source": self.source, "robot": self.robot, "task": self.task,
                "policy_id": self.policy_id, "start_state_id": self.start_state_id,
                "start_state": self.start_state,
                "outcome": {"success": self.success, "final_pose": self.final_pose, "score": self.score},
                "rate_hz": self.rate_hz, "licence": self.licence, "citation": self.citation,
                "metadata": self.metadata}


# ------------------------------------------------------------------------------------------------ storage
def _safe_name(episode_id: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", episode_id).strip("._") or "episode"
    name, k = base, 1
    while name.lower() in used:
        k += 1
        name = f"{base}_{k}"
    used.add(name.lower())
    return name + ".npz"


def _npz_bytes(ep: RealEpisode) -> bytes:
    arrays = {"actions": ep.actions, **{OBS_PREFIX + k: v for k, v in ep.observations.items()}}
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_episodes(folder: str | Path, episodes: Iterable[RealEpisode], **info: Any) -> Path:
    """Write a record set to ``folder`` and return the path of its ``index.json``.

    ``info`` keys (dataset revision, converter, notes) are stored at the top of the index. The folder may
    exist but must not already hold a record set.
    """
    folder = Path(folder)
    index_path = folder / INDEX_NAME
    if index_path.exists():
        raise FileExistsError(f"{index_path} exists; write a record set to a new folder")
    eps = list(episodes)
    ids = [e.episode_id for e in eps]
    if len(set(ids)) != len(ids):
        raise ValueError("episode ids must be unique")
    (folder / EPISODE_DIR).mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    entries = []
    for ep in eps:
        name = _safe_name(ep.episode_id, used)
        data = _npz_bytes(ep)
        (folder / EPISODE_DIR / name).write_bytes(data)
        entries.append({**ep.meta(), "file": f"{EPISODE_DIR}/{name}", "sha256": _sha256(data),
                        "arrays": {"actions": list(ep.actions.shape),
                                   **{OBS_PREFIX + k: list(v.shape) for k, v in ep.observations.items()}}})
    index = {"format": FORMAT, "schema_version": SCHEMA_VERSION, **info, "episodes": entries}
    index_path.write_text(json.dumps(index, indent=1, allow_nan=False) + "\n")
    return index_path


def read_index(folder: str | Path) -> dict:
    """The ``index.json`` of a record set, after checking its format and schema version."""
    path = Path(folder) / INDEX_NAME
    index = json.loads(path.read_text())
    if not isinstance(index, dict) or index.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} index")
    version = index.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version!r} is not supported (this code reads {SCHEMA_VERSION})")
    if not isinstance(index.get("episodes"), list):
        raise ValueError(f"{path}: episodes must be a list")
    return index


def read_episodes(folder: str | Path, verify: bool = True) -> list[RealEpisode]:
    """All episodes of a record set, in index order.

    With ``verify`` (the default) every ``.npz`` file must match the SHA-256 and array shapes in the index.
    """
    folder = Path(folder)
    index = read_index(folder)
    out = []
    for entry in index["episodes"]:
        if Path(entry["file"]).is_absolute() or ".." in Path(entry["file"]).parts:
            raise ValueError(f"{entry['episode_id']}: file {entry['file']!r} is outside the record set")
        data = (folder / entry["file"]).read_bytes()
        if verify and _sha256(data) != entry.get("sha256"):
            raise ValueError(f"{entry['episode_id']}: SHA-256 of {entry['file']} does not match the index")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        if verify:
            shapes = {k: list(v.shape) for k, v in arrays.items()}
            if shapes != entry.get("arrays"):
                raise ValueError(f"{entry['episode_id']}: arrays {shapes} do not match the index {entry.get('arrays')}")
        o = entry.get("outcome") or {}
        out.append(RealEpisode(
            episode_id=entry["episode_id"], source=entry["source"], robot=entry["robot"], task=entry["task"],
            licence=entry["licence"], citation=entry["citation"], policy_id=entry.get("policy_id"),
            start_state_id=entry.get("start_state_id"), start_state=entry.get("start_state") or {},
            actions=arrays.get("actions", np.zeros((0, 0), np.float32)),
            observations={k[len(OBS_PREFIX):]: v for k, v in arrays.items() if k.startswith(OBS_PREFIX)},
            success=o.get("success"), final_pose=o.get("final_pose"), score=o.get("score"),
            rate_hz=entry.get("rate_hz"), metadata=entry.get("metadata") or {}))
    return out


# ------------------------------------------------------------------------------------------------ converters
def from_track(track: str | Path | Mapping[str, Any], score_fn: Callable[[np.ndarray], float] | None = None,
               success_threshold: float = 0.95, source: str = COLUMBIA_PUSHT, robot: str = "ur5",
               task: str = "push-t", licence: str = COLUMBIA_LICENCE, citation: str = COLUMBIA_CITATION,
               rate_hz: float = 10.0) -> list[RealEpisode]:
    """Episodes of the real Push-T track file, one per dataset episode, in episode order.

    The track file (``real_pusht_track.npz``) has, per dataset frame in dataset order, the tracked T ``T``
    (x, y, yaw in the robot frame, fit score, visible red pixels), the recorded pusher ``S`` (x, y),
    the episode ``ep`` and the visible share of the T ``vis_frac``. Each episode keeps these as observations
    ``t_track`` (all five columns), ``pusher_xy`` and ``vis_frac``; its actions are the pusher displacement
    from each frame to the next (metres per 10 Hz frame, so one action fewer than frames), its start state
    the first frame's T pose and pusher, and its ``final_pose`` the last frame's T pose. The file does not
    store the goal, so ``score`` is left empty unless ``score_fn(final_pose)`` gives it (for example the
    coverage of ``scripts/real2sim/replay_episodes.py``); ``success`` is then ``score >= success_threshold``.
    Frame indices, the scale of the real T and the fitted physics go to ``metadata``.
    """
    z = np.load(track, allow_pickle=False) if isinstance(track, (str, Path)) else track
    T, S, ep = np.asarray(z["T"]), np.asarray(z["S"]), np.asarray(z["ep"])
    vf = np.asarray(z["vis_frac"]) if "vis_frac" in z else None
    if not (len(T) == len(S) == len(ep)):
        raise ValueError(f"T, S and ep must have one row per frame (got {len(T)}, {len(S)}, {len(ep)})")
    shared = {"scale": float(z["scale"])} if "scale" in z else {}
    if "rod_r" in z:
        shared["rod_r"] = float(z["rod_r"])
    if "fit_params" in z:
        shared["fit_params"] = json.loads(str(z["fit_params"]))
    out = []
    for e in sorted({int(x) for x in ep}):
        rows = np.nonzero(ep == e)[0]
        if np.any(np.diff(rows) != 1):
            raise ValueError(f"episode {e}: its frames are not contiguous in the track file")
        t, s = T[rows], S[rows]
        obs = {"t_track": t, "pusher_xy": s}
        if vf is not None:
            obs["vis_frac"] = vf[rows]
        final = t[-1, :3]
        score = float(score_fn(final)) if score_fn is not None else None
        out.append(RealEpisode(
            episode_id=f"columbia_pusht/{e:04d}", source=source, robot=robot, task=task, licence=licence,
            citation=citation, start_state={"t_pose": t[0, :3].tolist(), "pusher_xy": s[0].tolist()},
            actions=np.diff(s, axis=0), observations=obs, final_pose=final.tolist(), score=score,
            success=None if score is None else score >= success_threshold, rate_hz=rate_hz,
            metadata={"dataset_episode": e, "first_frame": int(rows[0]), "frames": int(len(rows)), **shared}))
    return out


def to_track_arrays(episodes: Iterable[RealEpisode]) -> dict[str, np.ndarray]:
    """The per-frame arrays ``T``, ``S``, ``ep`` (and ``vis_frac``) of the track file, rebuilt from episodes."""
    eps = sorted(episodes, key=lambda e: e.metadata["first_frame"])
    out = {"T": np.concatenate([e.observations["t_track"] for e in eps]),
           "S": np.concatenate([e.observations["pusher_xy"] for e in eps]),
           "ep": np.concatenate([np.full(len(e.observations["t_track"]), e.metadata["dataset_episode"], np.int32)
                                 for e in eps])}
    if all("vis_frac" in e.observations for e in eps):
        out["vis_frac"] = np.concatenate([e.observations["vis_frac"] for e in eps])
    return out


def from_real_result(result: Mapping[str, Any], success_threshold: float | None = None,
                     licence: str = "", citation: str = "") -> list[RealEpisode]:
    """Episodes of a result document with real ground truth (``modo_sim.bench.real_results``).

    One outcome-only episode per (policy, start pose), policy by policy in file order and start poses in the
    order of ``summary.start_pose_ids``: ``score`` is the real final coverage, ``success`` whether it reaches
    ``success_threshold`` (default: the benchmark's success coverage), and the provenance record (video,
    tracker and any other keys) goes to ``metadata``. The world model's prediction is not a real outcome and
    is left out. Raises ValueError if the document is not a valid real-ground-truth result.
    """
    from modo_sim.bench import real_results as rr
    from modo_sim.bench.metrics import SUCCESS_COVERAGE

    problems = rr.validate(result)
    if problems:
        raise ValueError("invalid real-ground-truth result: " + "; ".join(problems))
    thr = SUCCESS_COVERAGE if success_threshold is None else float(success_threshold)
    s = result["summary"]
    source = str(s.get("dataset") or s.get("source") or "real-ranking-study")
    robot, task = str(s.get("robot") or "unknown"), str(s.get("env_id") or "unknown")
    out = []
    for row in result["policies"]:
        for sid, g, e in zip(s["start_pose_ids"], row["gt_final_coverage_per_seed"], row["episodes"]):
            meta = {k: v for k, v in e.items() if k != "start_pose_id"}
            out.append(RealEpisode(
                episode_id=f"{row['policy']}/{sid}", source=source, robot=robot, task=task, licence=licence,
                citation=citation, policy_id=str(row["policy"]), start_state_id=str(sid), score=float(g),
                success=float(g) >= thr, metadata=meta))
    return out


def to_real_outcomes(episodes: Iterable[RealEpisode], start_pose_ids: list | None = None
                     ) -> tuple[dict[str, list[float]], dict[str, list[dict]], list[str]]:
    """Per-policy real outcomes of outcome records, as ``real_results.build`` takes them.

    Returns ``(scores, provenance, start_pose_ids)``: ``scores[policy]`` the real final coverages and
    ``provenance[policy]`` the episode records (``start_pose_id`` plus ``metadata``), both in the order of
    ``start_pose_ids`` (default: the order in which start poses first appear). Every policy must have exactly
    one scored episode per start pose.
    """
    eps = list(episodes)
    if start_pose_ids is None:
        start_pose_ids = list(dict.fromkeys(str(e.start_state_id) for e in eps))
    ids = [str(x) for x in start_pose_ids]
    by: dict[str, dict[str, RealEpisode]] = {}
    for e in eps:
        if e.policy_id is None or e.start_state_id is None or e.score is None:
            raise ValueError(f"{e.episode_id}: needs policy_id, start_state_id and score")
        slot = by.setdefault(e.policy_id, {})
        if e.start_state_id in slot:
            raise ValueError(f"{e.episode_id}: policy {e.policy_id} has two episodes from {e.start_state_id}")
        slot[e.start_state_id] = e
    scores, prov = {}, {}
    for pol, slot in by.items():
        missing = [i for i in ids if i not in slot]
        if missing or len(slot) != len(ids):
            raise ValueError(f"policy {pol}: start poses do not match {ids} (missing {missing})")
        scores[pol] = [float(slot[i].score) for i in ids]  # type: ignore[arg-type]
        prov[pol] = [{"start_pose_id": i, **slot[i].metadata} for i in ids]
    return scores, prov, ids
