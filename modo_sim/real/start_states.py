# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start states matched to real data (issue #466).

Modo draws start states uniformly (block within 16 cm of the goal, any yaw, pusher at least ``spawn_clearance``
away). Real datasets start from their own distribution. This module fits that distribution from real episodes
and draws start lists from it, so the benchmark can ask whether rankings change when simulated starts look like
real ones.

* :func:`real_starts` reads the first confident frame of each real Push-T episode (``RealEpisode`` records of
  :func:`modo_sim.real.records.from_track`) and expresses it in Modo's frame: goal T at the origin with yaw 0,
  positions divided by the real T's scale. The goal is not recorded in the dataset, so by default it is the
  median final pose over the episodes, the rule of ``scripts/real2sim/replay_episodes.py``.
* :class:`StartSampler` is a smoothed bootstrap (a Gaussian kernel density estimate): draw a real start, add
  Gaussian noise with Scott's-rule bandwidth per dimension (yaw wrapped), and keep the draw only if Modo could
  have started there (block within the workspace, pusher clear of the block, the same clearance as Modo's
  default reset).
* :func:`make_start_list` / :func:`load_start_list` write and read a start list with the SHA-256 of its poses.
  Its ids are ``REAL_FIRST_ID`` onwards, a range of its own, apart from the dev and locked test seeds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from modo_sim.real.records import RealEpisode

KEYS = ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")
REAL_FIRST_ID = 800_000          # ids of real-matched start lists; dev 200000-599999, OOD 600000+, test 900000+
BLOCK_LIMIT = 0.25               # block centre within +-25 cm (the pusher's workspace is +-31.5 cm)
PUSHER_LIMIT = 0.30


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _circ_median(a: np.ndarray) -> float:
    """A robust centre of angles: the angle minimising the summed wrapped distance, among the data points."""
    a = np.asarray(a, float)
    d = np.abs(_wrap(a[:, None] - a[None, :])).sum(1)
    return float(a[int(np.argmin(d))])


def to_goal_frame(pose: np.ndarray, goal: np.ndarray, scale: float, center: Sequence[float] = (0.0, 0.0)
                  ) -> np.ndarray:
    """(x, y, yaw) in the real frame -> Modo's frame: relative to the goal, rotated by -goal yaw, divided by scale."""
    pose, goal = np.asarray(pose, float), np.asarray(goal, float)
    c, s = np.cos(-goal[2]), np.sin(-goal[2])
    dx, dy = pose[..., 0] - goal[0], pose[..., 1] - goal[1]
    x, y = (c * dx - s * dy) / scale, (s * dx + c * dy) / scale
    return np.stack([x, y, _wrap(pose[..., 2] - goal[2])], -1)


def _first_confident(t: np.ndarray, vis: np.ndarray | None, min_score: float, min_visible: float) -> int | None:
    ok = np.all(np.isfinite(t[:, :3]), axis=1)
    if t.shape[1] >= 4:
        ok &= t[:, 3] >= min_score
    if vis is not None:
        ok &= np.asarray(vis) >= min_visible
    idx = np.nonzero(ok)[0]
    return int(idx[0]) if len(idx) else None


def real_starts(episodes: Sequence[RealEpisode], scale: float, goal: Sequence[float] | None = None,
                min_score: float = 0.95, min_visible: float = 0.6) -> dict[str, Any]:
    """Start states of real Push-T episodes in Modo's frame: ``{"starts": (n, 5) array in KEYS order, "goal",
    "episodes": ids used, "skipped": ids without a confident frame}``.

    Each episode needs observations ``t_track`` (x, y, yaw[, score, ...]) and ``pusher_xy``, real frame, metres.
    ``goal`` (x, y, yaw, real frame) defaults to the median final pose of the episodes.
    """
    firsts, lasts, used, skipped = [], [], [], []
    for e in episodes:
        t = np.asarray(e.observations["t_track"], float)
        vis = e.observations.get("vis_frac")
        i = _first_confident(t, vis, min_score, min_visible)
        j = _first_confident(t[::-1], None if vis is None else np.asarray(vis)[::-1], min_score, min_visible)
        if i is None or j is None:
            skipped.append(e.episode_id)
            continue
        firsts.append((t[i, :3], np.asarray(e.observations["pusher_xy"], float)[i]))
        lasts.append(t[len(t) - 1 - j, :3])
        used.append(e.episode_id)
    if not firsts:
        raise ValueError("no episode has a confident frame")
    L = np.array(lasts)
    g = np.array(goal, float) if goal is not None else np.array([np.median(L[:, 0]), np.median(L[:, 1]),
                                                                  _circ_median(L[:, 2])])
    rows = []
    for tp, pp in firsts:
        t_m = to_goal_frame(tp, g, scale)
        p_m = to_goal_frame(np.array([pp[0], pp[1], 0.0]), g, scale)
        rows.append([t_m[0], t_m[1], t_m[2], p_m[0], p_m[1]])
    return {"starts": np.array(rows), "goal": g.tolist(), "episodes": used, "skipped": skipped}


def valid_start(s: np.ndarray, clearance: float) -> bool:
    """Whether Modo could start here: block within +-BLOCK_LIMIT, pusher within +-PUSHER_LIMIT and clear of it."""
    t_x, t_y, _, p_x, p_y = (float(v) for v in s)
    return (abs(t_x) <= BLOCK_LIMIT and abs(t_y) <= BLOCK_LIMIT and abs(p_x) <= PUSHER_LIMIT
            and abs(p_y) <= PUSHER_LIMIT and float(np.hypot(p_x - t_x, p_y - t_y)) >= clearance)


class StartSampler:
    """Smoothed bootstrap of real start states (a Gaussian KDE with Scott's-rule bandwidth per dimension)."""

    def __init__(self, starts: np.ndarray, clearance: float | None = None, bandwidth_scale: float = 1.0) -> None:
        S = np.asarray(starts, float)
        if S.ndim != 2 or S.shape[1] != 5 or len(S) < 2:
            raise ValueError("starts must be (n >= 2, 5) in the order t_x, t_y, t_yaw, pusher_x, pusher_y")
        self.starts = S
        n = len(S)
        sd = S.std(0, ddof=1)
        yaw = S[:, 2]
        R = np.hypot(np.cos(yaw).mean(), np.sin(yaw).mean())
        sd[2] = np.sqrt(max(-2 * np.log(max(R, 1e-12)), 0.0))          # circular standard deviation
        self.bandwidth = bandwidth_scale * sd * n ** (-1 / (5 + 4))        # Scott's rule, d = 5
        if clearance is None:
            from modo_sim.physics.mujoco_backend import MujocoBackend
            clearance = float(MujocoBackend().spawn_clearance)
        self.clearance = float(clearance)

    def sample(self, n: int, seed: int, max_tries: int = 1000) -> np.ndarray:
        """``n`` start states, (n, 5), drawn with ``numpy.random.default_rng(seed)``."""
        rng = np.random.default_rng(seed)
        out: list[np.ndarray] = []
        tries = 0
        while len(out) < n:
            tries += 1
            if tries > max_tries * n:
                raise RuntimeError("could not draw valid start states; the real starts lie outside Modo's range")
            s = self.starts[rng.integers(len(self.starts))] + rng.normal(0.0, 1.0, 5) * self.bandwidth
            s[2] = _wrap(s[2])
            if valid_start(s, self.clearance):
                out.append(s)
        return np.array(out)


def poses_sha256(poses: Sequence[Mapping[str, float]]) -> str:
    """SHA-256 of a start list's poses as compact JSON (keys sorted)."""
    return hashlib.sha256(json.dumps(list(poses), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_start_list(samples: np.ndarray, source: Mapping[str, Any], first_id: int = REAL_FIRST_ID) -> dict:
    """A start-list document: one pose per row of ``samples`` with ids from ``first_id``, plus its SHA-256."""
    poses = [{"id": int(first_id + i), **{k: round(float(v), 6) for k, v in zip(KEYS, row)}}
             for i, row in enumerate(np.asarray(samples, float))]
    return {"kind": "modo_start_list", "version": 1, "source": dict(source), "first_id": int(first_id),
            "n": len(poses), "poses": poses, "sha256": poses_sha256(poses)}


def load_start_list(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("kind") != "modo_start_list":
        raise ValueError(f"{path} is not a start list")
    if poses_sha256(d["poses"]) != d.get("sha256"):
        raise ValueError(f"{path}: SHA-256 of the poses does not match the stored one")
    return d


def uniform_starts(n: int, first_seed: int, env_id: str = "ModoPushT-v0") -> list[dict]:
    """Modo's own start states for seeds ``first_seed ..`` (the benchmark's reset), as pose dicts."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401

    env = gym.make(env_id, obs_mode="state").unwrapped
    out = []
    try:
        for seed in range(first_seed, first_seed + n):
            env.reset(seed=seed)
            q, d = env.backend._qpos_idx, env.backend.data  # type: ignore[attr-defined]
            out.append({"id": seed, **{k: float(d.qpos[q[k]]) for k in KEYS}})
    finally:
        env.close()
    return out
