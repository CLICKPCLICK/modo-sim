# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Recorded rollouts: score a world model that cannot run here (issue #435).

Large video world models need a GPU. They can still be scored on a CPU: run the model elsewhere with
:class:`Recorder`, which wraps it behind the world-model API and writes every imagined episode to a folder, then
score that folder here with the world-model spec ``recorded:<folder>``.

A recording is a folder with ``manifest.json`` and one ``.npz`` file per episode. Each episode is keyed by the
SHA-256 of its context (the real frames and actions the harness gave ``reset``), and stores the actions it was
stepped with and the poses the model returned. One context can have several recorded episodes (the harness runs the
model on the policy's own actions and again on the physics actions); on replay, the episode is the one whose recorded
actions match the actions the harness gives. :class:`RecordedWorldModel` refuses a recording that does not fit the
run, instead of scoring something else:

- the manifest's format, protocol, task, context length or horizon differ from the run;
- a file's SHA-256 differs from the one in the manifest (the file was changed after recording);
- no episode was recorded for the context the harness gives (another policy, start state or render);
- the harness steps with an action that differs from the recorded one (the policy or protocol changed), or steps
  past the recorded horizon.

The format is described in ``docs/benchmark/recorded-rollouts.md``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI

__all__ = ["FORMAT", "Recorder", "RecordedWorldModel", "context_key", "file_sha256"]

FORMAT = "modo-recorded-rollouts/1"
ACTION_TOL = 1e-6


def context_key(frames: np.ndarray, actions: np.ndarray) -> str:
    """SHA-256 of the context given to ``reset``: uint8 frames and float32 actions, with their shapes."""
    f = np.ascontiguousarray(np.asarray(frames, dtype=np.uint8))
    a = np.ascontiguousarray(np.asarray(actions, dtype=np.float32))
    h = hashlib.sha256()
    h.update(repr((f.shape, a.shape)).encode())
    h.update(f.tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Recorder(WorldModelAPI):
    """Wrap a world model and record every episode it imagines into ``folder``.

    Call :meth:`close` (or use it as a context manager) after the run to write ``manifest.json``. ``protocol``,
    ``env_id`` and ``horizon`` must be those of the run being recorded; they are checked when the recording is scored.
    """

    def __init__(self, model: Any, folder: str | Path, protocol: str, env_id: str, horizon: int) -> None:
        self.model = model
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.context = int(model.context)
        self.name = str(model.name)
        self.meta = {"format": FORMAT, "model": self.name, "protocol": str(protocol), "env_id": str(env_id),
                     "context": self.context, "horizon": int(horizon)}
        self.episodes: list[tuple[str, str]] = []
        self._key: str | None = None
        self._actions: list[np.ndarray] = []
        self._poses: list[np.ndarray] = []

    def _flush(self) -> None:
        if self._key is None:
            return
        name = f"{len(self.episodes):06d}_{self._key[:12]}.npz"
        path = self.folder / name
        np.savez(path, context_key=np.array(self._key), actions=np.asarray(self._actions, np.float32).reshape(-1, 2),
                 poses=np.asarray(self._poses, np.float64))
        self.episodes.append((self._key, name))
        self._key = None

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        self._flush()
        poses = np.asarray(self.model.reset(frames, actions), dtype=np.float64)
        self._key = context_key(frames, actions)
        self._actions, self._poses = [], list(poses)
        return poses

    def step(self, action: np.ndarray) -> np.ndarray:
        pose = np.asarray(self.model.step(action), dtype=np.float64)
        self._actions.append(np.asarray(action, np.float32).reshape(2))
        self._poses.append(pose)
        return pose

    def close(self) -> Path:
        """Write the last episode and ``manifest.json``; return the manifest's path."""
        self._flush()
        entries = [{"context_key": k, "file": f, "sha256": file_sha256(self.folder / f)}
                   for k, f in self.episodes]
        out = self.folder / "manifest.json"
        out.write_text(json.dumps({**self.meta, "episodes": entries}, indent=1) + "\n", encoding="utf-8")
        return out

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RecordedWorldModel(WorldModelAPI):
    """Replay a recording made with :class:`Recorder`, refusing anything that does not match (see the module doc)."""

    def __init__(self, folder: str | Path, protocol: str | None = None, env_id: str | None = None,
                 horizon: int | None = None) -> None:
        self.folder = Path(folder)
        man = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if man.get("format") != FORMAT:
            raise ValueError(f"{self.folder}: format {man.get('format')!r}, expected {FORMAT!r}")
        for k, want in (("protocol", protocol), ("env_id", env_id), ("horizon", horizon)):
            if want is not None and man.get(k) != want:
                raise ValueError(f"{self.folder}: recorded with {k}={man.get(k)!r}, this run uses {want!r}")
        self.manifest = man
        self.context = int(man["context"])
        self.name = f"recorded:{man.get('model', 'model')}"
        self.horizon = int(man["horizon"])
        self.index: dict[str, list[dict]] = {}
        for e in man["episodes"]:
            self.index.setdefault(e["context_key"], []).append(e)
        self._cands: list[tuple[np.ndarray, np.ndarray]] = []
        self._t = 0

    def _load(self, key: str) -> list[tuple[np.ndarray, np.ndarray]]:
        entries = self.index.get(key)
        if not entries:
            raise KeyError("no recorded episode for this context (another policy, start state, render or task?)")
        out = []
        for e in entries:
            path = self.folder / e["file"]
            if file_sha256(path) != e["sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from the manifest; the recording was changed")
            with np.load(path) as z:
                if str(z["context_key"]) != key:
                    raise ValueError(f"{path}: holds another episode than the manifest says")
                out.append((z["actions"], z["poses"]))
        return out

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        self._cands = self._load(context_key(frames, actions))
        self._t = 0
        return self._cands[0][1][: self.context].copy()

    def step(self, action: np.ndarray) -> np.ndarray:
        if not self._cands:
            raise RuntimeError("step() before reset()")
        a = np.asarray(action, np.float32).reshape(2)
        longer = [c for c in self._cands if self._t < len(c[0])]
        if not longer:
            raise ValueError(f"stepped past the recorded {len(self._cands[0][0])} steps")
        match = [c for c in longer if np.max(np.abs(a - c[0][self._t])) <= ACTION_TOL]
        if not match:
            raise ValueError(f"step {self._t}: action {a.tolist()} differs from the recorded "
                             f"{longer[0][0][self._t].tolist()} (another policy or protocol?)")
        self._cands = match
        self._t += 1
        return match[0][1][self.context + self._t - 1].copy()
