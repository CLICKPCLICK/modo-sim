# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Replay real Push-T episodes in MuJoCo and write how each one ends, in reality and in the replay.

    python scripts/real2sim/replay_episodes.py --poses runs/real_pusht_lerobot/t_track.npy \\
        --scale-file runs/real_pusht_lerobot/s_h.npy --out real_replay.jsonl

Inputs

* **Pusher motion**: the LeRobot copy of the real Push-T dataset of Diffusion Policy
  (``lerobot/columbia_cairlab_pusht_real``). Only ``data/chunk-000/file-000.parquet`` is downloaded (no video):
  per frame (10 Hz) the episode, the frame index and ``observation.state``, whose first two values are the pusher
  x, y in the robot frame (metres). ``--data`` reads a local copy instead.
* **T poses**: the dataset does not record the block, so its pose comes from the camera. ``--poses`` is either
  ``t_track.npy`` of ``scripts/real2sim/dynamics/track_t.py`` (one row per dataset frame, in dataset order:
  x, y, yaw in the robot frame, a fit score in [0, 1], visible red pixels) or a CSV with columns
  ``episode_index, frame_index, x, y, yaw`` and optionally ``score``.
* **Scale**: the real T is ``scale`` times Modo's T (``--scale``, or ``--scale-file`` = ``s_h.npy`` of
  ``fit_t_size.py``). Real coordinates map to Modo's as ``(xy - center) / scale`` with ``--center`` (default
  0.53, 0 m, the middle of the real workspace).

For each episode the first and last frames whose pose score is at least ``--min-score`` are its start and end.
The real pusher path between them is replayed open loop in Modo's Push-T scene without its rails and workspace
limit (the real table has neither), starting from the real start pose, with five 20 ms Modo steps per 10 Hz real
frame. Both the real and the replayed final pose are scored like the benchmark, by coverage of a goal outline.
The goal is not recorded, so it is the median final real pose over the episodes (the operators stop when the T
sits on the outline) unless ``--goal x y yaw`` gives it.

Output (``--out``, one JSON object per line, one line per episode, in episode order)::

    {"episode": 0, "start_frame": 3, "end_frame": 171, "frames": 168,
     "real_start_coverage": 0.12, "real_final_coverage": 0.91, "sim_final_coverage": 0.74,
     "final_position_error_cm": 2.3, "final_yaw_error_deg": 8.1,
     "real_success": false, "sim_success": false}

Coverages are fractions in [0, 1]; success is coverage of at least ``--success`` (default 0.95, as in Modo).
Positions are compared in the real frame. A last line ``{"summary": ...}`` holds the goal pose, the settings,
the number of episodes, the Spearman correlation of real and replayed final coverage across episodes, and the
share of episodes whose success verdict agrees. Episodes without two confident frames are listed in
``summary.skipped``.

Not modelled: the real rod's radius and friction (Modo's pusher is used), the arm, and any physics fitted to the
real data (``scripts/real2sim/dynamics/fit_physics.py`` does that).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH, MujocoBackend  # noqa: E402

REPO = "lerobot/columbia_cairlab_pusht_real"
DATA_FILE = "data/chunk-000/file-000.parquet"
SUBSTEPS = 5          # Modo 20 ms steps per real 10 Hz frame


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def circular_median(a: np.ndarray) -> float:
    m = float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))
    return float(wrap(m + np.median(wrap(a - m))))


# ------------------------------------------------------------------------------------------------ inputs
def load_pusher(data: str | Path | None = None) -> dict[int, np.ndarray]:
    """Pusher x, y (robot frame, m) per episode at 10 Hz, plus the dataset row of each frame."""
    import pandas as pd

    if data is None:
        from huggingface_hub import hf_hub_download

        data = hf_hub_download(REPO, DATA_FILE, repo_type="dataset")
    d = pd.read_parquet(data)
    xy = np.stack(d["observation.state"].to_numpy())[:, :2].astype(np.float64)
    out = {}
    for e in np.unique(d["episode_index"].to_numpy()):
        rows = np.nonzero(d["episode_index"].to_numpy() == e)[0]
        rows = rows[np.argsort(d["frame_index"].to_numpy()[rows])]
        out[int(e)] = {"rows": rows, "pusher": xy[rows]}
    return out


def load_poses(path: str | Path, episodes: dict[int, dict]) -> dict[int, np.ndarray]:
    """T pose per frame of each episode: (frames, 4) = x, y, yaw (robot frame), score (NaN when not tracked)."""
    path = Path(path)
    out = {}
    if path.suffix == ".npy":
        t = np.load(path)
        for e, ep in episodes.items():
            out[e] = t[ep["rows"], :4].astype(np.float64)
        return out
    import pandas as pd

    p = pd.read_csv(path)
    if "score" not in p:
        p["score"] = 1.0
    for e, ep in episodes.items():
        arr = np.full((len(ep["rows"]), 4), np.nan)
        sub = p[p.episode_index == e]
        f = sub.frame_index.to_numpy()
        ok = f < len(arr)
        arr[f[ok]] = sub[["x", "y", "yaw", "score"]].to_numpy()[ok]
        out[e] = arr
    return out


# ------------------------------------------------------------------------------------------------ replay
def table_scene_xml() -> str:
    """Modo's Push-T scene without the rails and the workspace limit (the real table has neither)."""
    x = Path(DEFAULT_SCENE_PATH).read_text()
    x = re.sub(r'\s*<geom name="rail_[^>]*/>', "", x)
    x = x.replace('size="0.45 0.45 0.025"', 'size="2 2 0.025"')
    x = x.replace('range="-0.315 0.315" limited="true"', 'limited="false"')
    return x.replace('ctrlrange="-0.315 0.315" ctrllimited="true"', 'ctrllimited="false"')


class Replayer:
    """Open-loop replay of a real pusher path in MuJoCo, in Modo units (real / scale, centred)."""

    def __init__(self, scale: float, center=(0.53, 0.0)) -> None:
        self.scale, self.center = float(scale), np.asarray(center, np.float64)
        self.model = mujoco.MjModel.from_xml_string(table_scene_xml())
        self.data = mujoco.MjData(self.model)
        jid = lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]  # noqa: E731
        self.iq = [jid(n) for n in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")]
        self.nstep = max(1, round(0.02 / self.model.opt.timestep))

    def to_modo(self, xy):
        return (np.asarray(xy, np.float64) - self.center) / self.scale

    def to_real(self, xy):
        return np.asarray(xy, np.float64) * self.scale + self.center

    def run(self, t0, pusher) -> np.ndarray:
        """Real start pose (x, y, yaw) and real pusher path (F, 2) -> real-frame T pose after the last frame."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        P = self.to_modo(pusher)
        tx, ty = self.to_modo(t0[:2])
        d.qpos[self.iq] = [tx, ty, t0[2], P[0, 0], P[0, 1]]
        d.ctrl[:2] = P[0]
        mujoco.mj_forward(m, d)
        for k in range(len(P) - 1):
            for j in range(1, SUBSTEPS + 1):
                d.ctrl[:2] = P[k] + (P[k + 1] - P[k]) * j / SUBSTEPS
                mujoco.mj_step(m, d, nstep=self.nstep)
        q = d.qpos[self.iq]
        return np.array([*self.to_real(q[:2]), float(wrap(q[2]))])


class Coverage:
    """Benchmark coverage of a real-frame T pose on a real-frame goal pose (computed in Modo units)."""

    def __init__(self, replayer: Replayer, goal) -> None:
        self.r, self.b = replayer, MujocoBackend()
        self.goal = np.asarray(goal, np.float64)

    def __call__(self, pose) -> float:
        g_xy, g_yaw = self.r.to_modo(self.goal[:2]), self.goal[2]
        t_xy, t_yaw = self.r.to_modo(np.asarray(pose)[:2]), float(np.asarray(pose)[2])
        cg, sg, ct, st = np.cos(g_yaw), np.sin(g_yaw), np.cos(t_yaw), np.sin(t_yaw)
        world = self.b._coverage_grid @ np.array([[cg, sg], [-sg, cg]]) + g_xy
        local = (world - t_xy) @ np.array([[ct, -st], [st, ct]])
        return float(np.mean(self.b.t_contains(local)))


# ------------------------------------------------------------------------------------------------ outcomes
def confident_span(poses: np.ndarray, min_score: float) -> tuple[int, int] | None:
    ok = np.nonzero(np.isfinite(poses[:, 0]) & (np.nan_to_num(poses[:, 3]) >= min_score))[0]
    return (int(ok[0]), int(ok[-1])) if len(ok) >= 2 and ok[-1] > ok[0] else None


def episode_outcomes(pusher: dict[int, dict], poses: dict[int, np.ndarray], scale: float, center=(0.53, 0.0),
                     goal=None, min_score: float = 0.95, success: float = 0.95) -> list[dict]:
    """Per-episode rows plus a final ``{"summary": ...}`` row (see the module docstring)."""
    from scipy.stats import spearmanr

    spans = {e: confident_span(poses[e], min_score) for e in sorted(pusher)}
    used = [e for e, s in spans.items() if s is not None]
    if goal is None:
        finals = np.array([poses[e][spans[e][1], :3] for e in used])
        goal = [float(np.median(finals[:, 0])), float(np.median(finals[:, 1])), circular_median(finals[:, 2])]
    rep = Replayer(scale, center)
    cov = Coverage(rep, goal)
    rows = []
    for e in used:
        s0, s1 = spans[e]
        real0, real1 = poses[e][s0, :3], poses[e][s1, :3]
        sim1 = rep.run(real0, pusher[e]["pusher"][s0:s1 + 1])
        rc, sc = cov(real1), cov(sim1)
        rows.append({"episode": e, "start_frame": s0, "end_frame": s1, "frames": s1 - s0,
                     "real_start_coverage": round(cov(real0), 4), "real_final_coverage": round(rc, 4),
                     "sim_final_coverage": round(sc, 4),
                     "final_position_error_cm": round(float(np.hypot(*(sim1[:2] - real1[:2]))) * 100, 2),
                     "final_yaw_error_deg": round(float(np.degrees(abs(wrap(sim1[2] - real1[2])))), 2),
                     "real_success": bool(rc >= success), "sim_success": bool(sc >= success)})
    rc = np.array([r["real_final_coverage"] for r in rows])
    sc = np.array([r["sim_final_coverage"] for r in rows])
    rho = float(spearmanr(rc, sc)[0]) if len(rows) > 2 and np.std(rc) > 0 and np.std(sc) > 0 else None
    summary = {"dataset": REPO, "episodes": len(rows), "skipped": [e for e, s in spans.items() if s is None],
               "goal_real_frame": [round(float(g), 5) for g in goal], "scale": scale, "center": list(center),
               "min_score": min_score, "success_threshold": success,
               "spearman_final_coverage": rho,
               "success_agreement": float(np.mean([r["real_success"] == r["sim_success"] for r in rows])) if rows else None}
    return rows + [{"summary": summary}]


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--poses", type=Path, required=True, help="t_track.npy of track_t.py, or a CSV (see the docstring)")
    p.add_argument("--data", type=Path, default=None, help="local data.parquet (default: download from LeRobot)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scale", type=float, help="real T size / Modo T size")
    g.add_argument("--scale-file", type=Path, help="s_h.npy of fit_t_size.py (first value is the scale)")
    p.add_argument("--center", type=float, nargs=2, default=(0.53, 0.0))
    p.add_argument("--goal", type=float, nargs=3, default=None, help="goal x y yaw in the robot frame")
    p.add_argument("--min-score", type=float, default=0.95)
    p.add_argument("--success", type=float, default=0.95)
    p.add_argument("--episodes", type=int, default=None, help="only the first N episodes")
    p.add_argument("--out", type=Path, default=Path("real_replay.jsonl"))
    a = p.parse_args(argv)
    scale = a.scale if a.scale is not None else float(np.load(a.scale_file).ravel()[0])
    pusher = load_pusher(a.data)
    if a.episodes:
        pusher = {e: pusher[e] for e in sorted(pusher)[:a.episodes]}
    rows = episode_outcomes(pusher, load_poses(a.poses, pusher), scale, tuple(a.center), a.goal, a.min_score,
                            a.success)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = rows[-1]["summary"]
    print(f"{s['episodes']} episodes ({len(s['skipped'])} skipped) -> {a.out}; Spearman of final coverage "
          f"{s['spearman_final_coverage']}, success agreement {s['success_agreement']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
