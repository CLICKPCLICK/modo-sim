# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Any real dataset in the LeRobot format as :class:`~modo_sim.real.records.RealEpisode` records (issue #489).

Many real robot datasets are published in the LeRobot layout: ``meta/info.json`` (fps, ``data_path`` and
``video_path`` templates, features), the frames in parquet files under ``data/`` (one file per episode in v2,
several episodes per file in v3) and, in v3, one row per episode in ``meta/episodes/*.parquet``. A small
:class:`ColumnMap` says which columns hold the state, the action, the episode and frame index, the timestamp and,
if the dataset has them, the reward and a success flag:

    from modo_sim.real.lerobot import ColumnMap, load_lerobot
    cmap = ColumnMap(source="lerobot/columbia_cairlab_pusht_real", robot="ur5", task="push-t",
                     licence="CC BY 4.0", citation="Chi et al., Diffusion Policy, RSS 2023")
    episodes = load_lerobot("path/to/local/copy", cmap)

or from a JSON mapping file, ``ColumnMap.from_json("mapping.json")``. State and actions are read by default;
``videos=True`` adds, per episode, where its frames are in the dataset's video files (file path and time range),
without decoding them. Nothing is downloaded: point the loader at a local copy (for example from
``huggingface_hub.snapshot_download``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from modo_sim.real.records import RealEpisode


@dataclass(frozen=True)
class ColumnMap:
    """Which LeRobot columns become what in a :class:`RealEpisode`.

    ``state`` becomes the observation stream ``state`` and ``action`` the actions; ``timestamp``, ``frame`` and
    ``reward`` (when present) become the streams ``timestamp``, ``frame_index`` and ``reward``, and each column in
    ``extra`` a stream of its own name. The episode's ``success`` comes from the boolean column ``success`` (its value
    at the last frame, or at any frame with ``success_rule="any"``); without one, from
    ``final reward >= reward_success_threshold`` when that is set; otherwise it stays empty. A column set to None
    is not read.
    """

    source: str
    robot: str = "unknown"
    task: str = "unknown"
    licence: str = ""
    citation: str = ""
    state: str = "observation.state"
    action: str | None = "action"
    episode: str = "episode_index"
    frame: str = "frame_index"
    timestamp: str | None = "timestamp"
    reward: str | None = "next.reward"
    success: str | None = None
    success_rule: str = "last"
    reward_success_threshold: float | None = None
    extra: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.success_rule not in ("last", "any"):
            raise ValueError("success_rule must be 'last' or 'any'")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ColumnMap:
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown mapping keys: {', '.join(unknown)}")
        d = dict(d)
        if "extra" in d:
            d["extra"] = tuple(d["extra"])
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> ColumnMap:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["extra"] = list(self.extra)
        return d


def read_info(root: str | Path) -> dict:
    """``meta/info.json`` of a local LeRobot dataset."""
    path = Path(root) / "meta" / "info.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: not a LeRobot dataset folder")
    return json.loads(path.read_text())


def _stack(values: Any, dtype: Any = np.float32) -> np.ndarray:
    """A parquet column of scalars or of fixed-length vectors as an array (frames, ...)."""
    vals = list(values)
    if vals and isinstance(vals[0], (list, tuple, np.ndarray)):
        return np.stack([np.asarray(v, dtype) for v in vals])
    return np.asarray(vals, dtype)


def _episode_meta(root: Path) -> dict[int, dict]:
    """Rows of ``meta/episodes/**/*.parquet`` (v3) by episode index; empty for v2 datasets."""
    import pandas as pd

    files = sorted((root / "meta" / "episodes").rglob("*.parquet")) if (root / "meta" / "episodes").exists() else []
    out: dict[int, dict] = {}
    for f in files:
        df = pd.read_parquet(f, columns=None)
        keep = [c for c in df.columns if not c.startswith("stats/")]
        for row in df[keep].to_dict("records"):
            index = int(row["episode_index"])
            if index in out:
                raise ValueError(f"duplicate episode_index {index} in episode metadata")
            out[index] = row
    return out


def _videos(info: dict, meta: dict, episode: int) -> dict[str, dict]:
    """Where an episode's frames are in each video file: path (from ``video_path``) and time range if known."""
    template = info.get("video_path")
    keys = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
    if not template or not keys:
        return {}
    chunks = int(info.get("chunks_size", 1000))
    out = {}
    for key in keys:
        fields = {"video_key": key, "episode_index": episode, "episode_chunk": episode // chunks,
                  "chunk_index": meta.get(f"videos/{key}/chunk_index"), "file_index": meta.get(f"videos/{key}/file_index")}
        try:
            path = template.format(**{k: (int(v) if isinstance(v, (int, np.integer, float)) else v)
                                      for k, v in fields.items() if v is not None})
        except (KeyError, ValueError):
            path = None
        ref: dict[str, Any] = {"path": path}
        for end in ("from_timestamp", "to_timestamp"):
            if f"videos/{key}/{end}" in meta:
                ref[end] = float(meta[f"videos/{key}/{end}"])
        out[key] = ref
    return out


def load_lerobot(root: str | Path, cmap: ColumnMap, episodes: Iterable[int] | None = None,
                 videos: bool = False) -> list[RealEpisode]:
    """Episodes of a local LeRobot dataset (v2 or v3 layout), in episode order.

    ``episodes`` keeps only those episode indices. Raises ValueError if a mapped column is missing.
    """
    root = Path(root)
    return _load_lerobot(root, cmap, episodes, videos, read_info(root), _episode_meta(root))


def _load_lerobot(root: Path, cmap: ColumnMap, episodes: Iterable[int] | None, videos: bool,
                  info: dict, meta: dict[int, dict]) -> list[RealEpisode]:
    """Share the frame reader with loaders that first select episodes by their metadata."""
    import pandas as pd

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    wanted = [cmap.state, cmap.action, cmap.episode, cmap.frame, cmap.timestamp, cmap.reward, cmap.success,
              *cmap.extra]
    required = [cmap.state, cmap.action, cmap.episode, cmap.frame, *cmap.extra, cmap.success]
    keep = None if episodes is None else {int(e) for e in episodes}
    frames = []
    for f in files:
        schema_cols = set(_parquet_columns(f))
        missing = [c for c in required if c is not None and c not in schema_cols]
        if missing:
            raise ValueError(f"{f.relative_to(root)} has no column(s) {', '.join(missing)}; check the column mapping")
        cols = [c for c in dict.fromkeys(wanted) if c is not None and c in schema_cols]
        df = pd.read_parquet(f, columns=cols)
        if keep is not None:
            df = df[df[cmap.episode].isin(keep)]
        if len(df):
            frames.append(df)
    if not frames:
        return []
    data = pd.concat(frames, ignore_index=True)
    fps = float(info["fps"]) if "fps" in info else None
    out = []
    for e, g in data.groupby(cmap.episode, sort=True):
        g = g.sort_values(cmap.frame)
        e = int(e)
        obs: dict[str, np.ndarray] = {"state": _stack(g[cmap.state])}
        if cmap.timestamp and cmap.timestamp in g:
            obs["timestamp"] = _stack(g[cmap.timestamp], np.float64)
        obs["frame_index"] = _stack(g[cmap.frame], np.int64)
        rew = _stack(g[cmap.reward]) if cmap.reward and cmap.reward in g else None
        if rew is not None:
            obs["reward"] = rew
        for col in cmap.extra:
            obs[col] = _stack(g[col])
        if cmap.action:
            act = _stack(g[cmap.action])
            actions = act.reshape(len(act), -1)
        else:
            actions = np.zeros((0, 0), np.float32)
        success = None
        if cmap.success:
            flags = _stack(g[cmap.success], bool)
            success = bool(flags[-1] if cmap.success_rule == "last" else flags.any())
        elif cmap.reward_success_threshold is not None and rew is not None and len(rew):
            success = bool(rew[-1] >= cmap.reward_success_threshold)
        m = meta.get(e, {})
        md: dict[str, Any] = {"dataset_episode": e, "frames": int(len(g)), "fps": fps,
                              "codebase_version": info.get("codebase_version"), "column_map": cmap.to_dict()}
        if "tasks" in m:
            md["tasks"] = [str(t) for t in np.atleast_1d(m["tasks"])]
        if videos:
            md["videos"] = _videos(info, m, e)
        out.append(RealEpisode(
            episode_id=f"{cmap.source}/{e:06d}", source=cmap.source, robot=cmap.robot, task=cmap.task,
            licence=cmap.licence, citation=cmap.citation, actions=actions, observations=obs, success=success,
            rate_hz=fps, metadata=md))
    return out


def _parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.read_schema(path).names)
