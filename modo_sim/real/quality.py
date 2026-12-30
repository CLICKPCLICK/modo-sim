# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Quality checks every real source passes before it is scored (issue #490).

Real episodes carry tracking failures and timing faults that silently corrupt scores. :func:`check_episode`
looks at one :class:`~modo_sim.real.records.RealEpisode` and lists its issues; :func:`check_episodes` gives a
report for many, and :func:`split_flagged` separates the episodes to keep from those to exclude, with the reasons,
so a result file can record why an episode was left out.

The checks (each issue names its check, the first step it concerns and what was found):

* ``nan``: a non-finite value in the actions or any observation stream;
* ``timestamp_order``: timestamps that do not increase;
* ``missing_frames``: a gap between timestamps longer than ``gap_factor`` times the nominal step (or, without
  timestamps, a jump in a ``frame_index`` stream);
* ``uneven_timestamps``: steps whose length differs from the nominal step by more than ``jitter`` of it;
* ``pose_jump``: the tracked object moving faster than ``max_speed`` (m/s) or turning faster than
  ``max_yaw_rate`` (rad/s) between two steps, which no pushed block does;
* ``tracking_dropout``: more than ``max_dropout`` of the steps marked invalid by a confidence mask.

Timestamps come from an observation stream (``timestamp`` by default) in seconds; without one, the nominal rate
``rate_hz`` is assumed and only the other checks run. The pose is read from a stream with x, y and yaw in its
first three columns (``t_track`` for the real Push-T track). Steps marked invalid by ``valid`` are left out of
the pose-jump check, which then compares consecutive valid steps over the time between them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np

from modo_sim.real.records import RealEpisode

CHECKS = ("nan", "timestamp_order", "missing_frames", "uneven_timestamps", "pose_jump", "tracking_dropout")


@dataclass(frozen=True)
class Limits:
    """Thresholds of the checks. The defaults are generous for a pushed tabletop block."""

    max_speed: float = 1.0          # m/s
    max_yaw_rate: float = 4 * np.pi  # rad/s (two turns a second)
    gap_factor: float = 1.5         # a step longer than 1.5 nominal steps is a gap
    jitter: float = 0.25            # a step 25% longer or shorter than nominal is uneven
    max_dropout: float = 0.2        # more than 20% invalid steps is a dropout


@dataclass
class Issue:
    check: str
    step: int
    detail: str


@dataclass
class EpisodeReport:
    episode_id: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def reasons(self) -> list[str]:
        """One line per check that failed, with the first step and the number of times."""
        by: dict[str, list[Issue]] = {}
        for i in self.issues:
            by.setdefault(i.check, []).append(i)
        return [f"{c}: {v[0].detail}" + (f" (and {len(v) - 1} more)" if len(v) > 1 else "") for c, v in by.items()]

    def to_json(self) -> dict:
        return {"episode_id": self.episode_id, "ok": self.ok, "reasons": self.reasons(),
                "issues": [asdict(i) for i in self.issues]}


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def check_episode(ep: RealEpisode, pose: str | None = None, timestamps: str = "timestamp",
                  valid: np.ndarray | None = None, rate_hz: float | None = None,
                  limits: Limits = Limits()) -> EpisodeReport:
    """The issues of one episode (see the module docstring for the checks)."""
    rep = EpisodeReport(ep.episode_id)
    add = rep.issues.append
    # non-finite values
    arrays = {"actions": ep.actions, **{f"obs/{k}": v for k, v in ep.observations.items()}}
    for name, arr in arrays.items():
        a = np.asarray(arr)
        if a.size and np.issubdtype(a.dtype, np.number):
            bad = ~np.isfinite(a.astype(float))
            if bad.any():
                step = int(np.argwhere(bad)[0][0])
                add(Issue("nan", step, f"{int(bad.sum())} non-finite value(s) in {name}, first at step {step}"))
    rate = rate_hz if rate_hz is not None else ep.rate_hz
    dt_nom = 1.0 / rate if rate else None
    # timing
    t = None
    if timestamps in ep.observations:
        t = np.asarray(ep.observations[timestamps], float).ravel()
        d = np.diff(t)
        finite = np.isfinite(d)
        back = np.nonzero(finite & (d <= 0))[0]
        for k in back[:20]:
            add(Issue("timestamp_order", int(k + 1), f"timestamp {t[k + 1]:.4f} s at step {k + 1} is not after "
                                                     f"{t[k]:.4f} s"))
        if dt_nom is None and finite.any() and (d[finite] > 0).any():
            dt_nom = float(np.median(d[finite & (d > 0)]))
        if dt_nom:
            gaps = np.nonzero(finite & (d > limits.gap_factor * dt_nom))[0]
            for k in gaps[:20]:
                add(Issue("missing_frames", int(k + 1), f"{d[k]:.4f} s between steps {k} and {k + 1} "
                                                        f"(about {int(round(d[k] / dt_nom)) - 1} missing)"))
            uneven = np.nonzero(finite & (d > 0) & (d <= limits.gap_factor * dt_nom)
                                & (np.abs(d - dt_nom) > limits.jitter * dt_nom))[0]
            if len(uneven):
                k0 = int(uneven[0])
                add(Issue("uneven_timestamps", k0 + 1, f"{len(uneven)} step(s) differ from {dt_nom:.4f} s by more "
                                                       f"than {limits.jitter:.0%}, first {d[k0]:.4f} s at step {k0 + 1}"))
    elif "frame_index" in ep.observations:
        f = np.asarray(ep.observations["frame_index"]).ravel().astype(np.int64)
        d = np.diff(f)
        for k in np.nonzero(d <= 0)[0][:20]:
            add(Issue("timestamp_order", int(k + 1), f"frame_index {f[k + 1]} at step {k + 1} is not after {f[k]}"))
        for k in np.nonzero(d > 1)[0][:20]:
            add(Issue("missing_frames", int(k + 1), f"frame_index jumps from {f[k]} to {f[k + 1]} at step {k + 1}"))
    # tracking dropouts
    n_steps = None
    if valid is not None:
        v = np.asarray(valid, bool).ravel()
        n_steps = len(v)
        share = 1.0 - v.mean() if len(v) else 0.0
        if share > limits.max_dropout:
            first = int(np.argmin(v)) if (~v).any() else 0
            add(Issue("tracking_dropout", first, f"{share:.0%} of {len(v)} steps have no confident pose "
                                                 f"(limit {limits.max_dropout:.0%})"))
    # pose jumps
    if pose is not None and pose in ep.observations:
        P = np.asarray(ep.observations[pose], float)
        if P.ndim != 2 or P.shape[1] < 3:
            raise ValueError(f"{ep.episode_id}: pose stream {pose!r} must have x, y and yaw in its first three columns")
        v = np.ones(len(P), bool) if valid is None else np.asarray(valid, bool).ravel()
        if n_steps is not None and n_steps != len(P):
            raise ValueError(f"{ep.episode_id}: valid has {n_steps} entries, the pose stream {len(P)}")
        v = v & np.all(np.isfinite(P[:, :3]), axis=1)
        idx = np.nonzero(v)[0]
        if len(idx) >= 2 and (t is not None or dt_nom is not None):
            tt = t[idx] if t is not None else idx * float(dt_nom or 0.0)
            dtt = np.diff(tt)
            ok = dtt > 0
            speed = np.hypot(*np.diff(P[idx, :2], axis=0).T)[ok] / dtt[ok]
            turn = np.abs(_wrap(np.diff(P[idx, 2])))[ok] / dtt[ok]
            steps = idx[1:][ok]
            fast = np.nonzero(speed > limits.max_speed)[0]
            spin = np.nonzero(turn > limits.max_yaw_rate)[0]
            for k in fast[:20]:
                add(Issue("pose_jump", int(steps[k]), f"moves at {speed[k]:.2f} m/s at step {int(steps[k])} "
                                                      f"(limit {limits.max_speed:g} m/s)"))
            for k in spin[:20]:
                add(Issue("pose_jump", int(steps[k]), f"turns at {turn[k]:.1f} rad/s at step {int(steps[k])} "
                                                      f"(limit {limits.max_yaw_rate:.1f} rad/s)"))
    rep.issues.sort(key=lambda i: (CHECKS.index(i.check), i.step))
    return rep


def check_episodes(episodes: Iterable[RealEpisode], **kwargs) -> list[EpisodeReport]:
    """:func:`check_episode` for every episode, with the same arguments (``valid`` must then be a mapping from
    episode id to mask, or None)."""
    valid = kwargs.pop("valid", None)
    return [check_episode(e, valid=None if valid is None else valid.get(e.episode_id), **kwargs) for e in episodes]


def summary(reports: Sequence[EpisodeReport]) -> dict:
    """Counts per check and the flagged episodes with their reasons, for a result file."""
    counts = {c: sum(any(i.check == c for i in r.issues) for r in reports) for c in CHECKS}
    return {"episodes": len(reports), "flagged": sum(not r.ok for r in reports),
            "episodes_per_check": {c: n for c, n in counts.items() if n},
            "flagged_episodes": {r.episode_id: r.reasons() for r in reports if not r.ok}}


def split_flagged(episodes: Sequence[RealEpisode], reports: Sequence[EpisodeReport]
                  ) -> tuple[list[RealEpisode], dict[str, list[str]]]:
    """Episodes without issues, and the excluded ones by id with their reasons."""
    by = {r.episode_id: r for r in reports}
    keep = [e for e in episodes if by[e.episode_id].ok]
    return keep, {e.episode_id: by[e.episode_id].reasons() for e in episodes if not by[e.episode_id].ok}


def track_confidence(t_track: np.ndarray, vis_frac: np.ndarray, min_score: float = 0.95,
                     min_visible: float = 0.6) -> np.ndarray:
    """The real Push-T track's confident frames: fit score and visible share of the T both high enough (the rule of
    ``scripts/real2sim/dynamics/segments.py``)."""
    return (np.asarray(t_track)[:, 3] >= min_score) & (np.asarray(vis_frac) >= min_visible)
