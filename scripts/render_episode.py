# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Render one benchmark episode as a side-by-side video: physics on the left, the world model's imagination on
the right, coverage curves below.

    python scripts/render_episode.py --world-model oracle --policy expert_eps0.25 --start-state 200003 --out ep.mp4
    python scripts/render_episode.py --result result.json --policy dp_pusht_state_step50000 --start-state 200000 \\
        --world-model kit/world_model/wm.pt --out ep.gif

The episode is the one the Fidelity Benchmark scores for that result row: the same policy, start state, horizon,
protocol and velocity estimator (``run_ground_truth`` and ``run_imagined`` of ``modo_sim.bench.protocol``). With
``--result`` the task, protocol, horizon, velocity and world model come from the result file (its recorded command);
flags given on the command line win.

Both panels are drawn from poses the same way (a top-down view of the table: target outline in green, the block,
the pusher, any posts), so a difference between the panels is a difference between physics and imagination, not
between two renderers. The right panel also shows the physics block as a faint outline. No OpenGL is needed, it
runs on CPU, and the frames are a pure function of the poses: the same episode gives the same frames.

``--policy`` takes a result row's policy name: ``expert_eps0.25``, ``cem_eps0``, ``chase_eps0``, ``random``,
``hold``, ``mpc_64_16``, ``sched_ramp_1.0``, or a checkpoint row (``dp_*``, ``bc_*``) with ``--policy-path``.
A ``dp_pusht_state_step*`` row without ``--policy-path`` is downloaded from the Fidelity Kit.

Output by ``--out``: ``.mp4`` (needs ``imageio`` with ``imageio-ffmpeg``), ``.gif`` (Pillow), or a folder, which gets
one PNG per step (``frame_0000.png``, ...).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import modo_sim  # noqa: F401  (registers the tasks, sets the rendering backend)

PANEL = 360          # pixels per table panel
PLOT_H = 150         # height of the coverage plot
SS = 2               # drawn at SS x size and downsampled, for smooth edges
COLORS = {"bg": (246, 244, 239), "table": (233, 229, 220), "target": (46, 160, 67), "block": (80, 98, 120),
          "ghost": (80, 98, 120), "pusher": (214, 84, 60), "post": (140, 140, 140), "text": (30, 30, 30),
          "physics": (46, 102, 175), "imagined": (230, 140, 30), "grid": (205, 200, 190)}


def policy_spec(name: str, path: str | None = None) -> tuple:
    """The ``make_policy`` spec for a result row's policy name (see the module docstring)."""
    if path:
        if name.startswith("bc"):
            return ("bc", path)
        if name.startswith("gbc"):
            return ("gbc", path)
        return ("dp", path)
    if name in ("random", "hold"):
        return (name,)
    m = re.fullmatch(r"(expert|cem|chase)_eps([0-9.]+)", name)
    if m:
        return (m.group(1), float(m.group(2)))
    m = re.fullmatch(r"mpc_(\d+)_(\d+)", name)
    if m:
        return ("mpc", int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"sched_([a-z]+)_([0-9.]+)", name)
    if m:
        return ("sched", m.group(1), float(m.group(2)))
    m = re.fullmatch(r"dp_pusht_state_step(\d+)", name)
    if m:
        from huggingface_hub import hf_hub_download

        from modo_sim.cli import KIT_REPO

        return ("dp", hf_hub_download(KIT_REPO, f"policies/{name}.pt"))
    raise ValueError(f"cannot build policy {name!r} from its name; pass --policy-path for a checkpoint")


def settings_from_result(path: Path) -> dict:
    """Task, protocol, horizon, velocity and world model recorded in a result file (missing keys are left out)."""
    s = json.loads(path.read_text(encoding="utf-8"))["summary"]
    out = {k: s[k] for k in ("env_id", "protocol", "horizon") if k in s}
    argv = str(s.get("command", "")).split()
    for flag, key in (("--world-model", "world_model"), ("--velocity", "velocity")):
        if flag in argv and argv.index(flag) + 1 < len(argv):
            out[key] = argv[argv.index(flag) + 1]
    return out


def rollout(world_model: str, spec: tuple, seed: int, env_id: str = "ModoPushT-v0", horizon: int = 150,
            protocol: str = "1.0", velocity: str = "diff") -> dict:
    """One scored episode: physics states and coverage, imagined poses and coverage, the hand-over step."""
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import (
        PROTOCOLS, coverage_of, episode_target, run_ground_truth, run_imagined,
    )
    from modo_sim.bench.world_model_api import load_world_model
    from modo_sim.env import scene_path
    from modo_sim.neural.velocity import VELOCITY_ESTIMATORS, make_velocity_estimator
    from modo_sim.physics.mujoco_backend import MujocoBackend

    matched, in_step = PROTOCOLS[protocol]
    xml = scene_path(env_id)
    wm = load_world_model(world_model, env_id=env_id)
    pol = make_policy(spec, xml)
    backend = MujocoBackend(xml_path=xml)
    vel_est = None
    if velocity == "learned":
        from modo_sim.neural.velocity import LinearVelocityEstimator

        vel_est = LinearVelocityEstimator.load()
    elif velocity in VELOCITY_ESTIMATORS:
        vel_est = make_velocity_estimator(velocity, backend.dt * 10)
    elif velocity == "controller":
        from modo_sim.neural.velocity import ControllerVelocityEstimator

        vel_est = ControllerVelocityEstimator(xml_path=xml)
    s, f, a, d, c = run_ground_truth(pol, seed, horizon, wm.context, matched, backend, env_id=env_id,
                                     n_frames=max(8, wm.context))
    target = episode_target(env_id, seed)
    poses, _ = run_imagined(pol, wm, s, f, a, seed, horizon, backend, gt_deltas=d if matched else None,
                            vel_est=vel_est, in_step=in_step, target=target)
    poses = np.asarray(poses, np.float64)
    wm_cov = np.array([coverage_of(backend, p[2:4], float(np.arctan2(p[5], p[4])), target) for p in poses])
    if target is None:
        txy, tyaw = backend.get_target_pose()
        target = (float(txy[0]), float(txy[1]), float(tyaw))
    import mujoco

    pg = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_geom")
    posts = [(backend.model.geom_pos[g][:2].copy(), float(backend.model.geom_size[g][0]))
             for g in backend.obstacle_geom_ids]
    return {"gt_states": np.asarray(s, np.float64), "gt_cov": np.asarray(c, np.float64), "wm_poses": poses,
            "wm_cov": wm_cov, "handover": wm.context - 1, "target": target, "t_boxes": backend.t_boxes,
            "pusher_r": float(backend.model.geom_size[pg][0]), "limit": float(backend.workspace_limit),
            "posts": posts, "policy": pol.name, "world_model": wm.name, "seed": seed, "env_id": env_id}


def _block_polys(boxes, xy, yaw) -> list[np.ndarray]:
    """World-frame corners of each box of the block at pose (xy, yaw)."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    out = []
    for center, half in boxes:
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half + center
        out.append(corners @ rot.T + np.asarray(xy))
    return out


def _table(ep: dict, pusher, block_xy, block_yaw, ghost=None) -> Image.Image:
    """One top-down panel."""
    n = PANEL * SS
    lim = ep["limit"] + 0.03
    img = Image.new("RGB", (n, n), COLORS["table"])
    dr = ImageDraw.Draw(img)

    def px(p):
        return [((float(x) + lim) / (2 * lim) * n, (lim - float(y)) / (2 * lim) * n) for x, y in np.atleast_2d(p)]

    w = 2 * SS
    for poly in _block_polys(ep["t_boxes"], ep["target"][:2], ep["target"][2]):
        dr.polygon(px(poly), outline=COLORS["target"], width=w)
    for centre, r in ep["posts"]:
        (cx, cy), = px(centre)
        rr = r / (2 * lim) * n
        dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=COLORS["post"])
    if ghost is not None:
        for poly in _block_polys(ep["t_boxes"], ghost[0], ghost[1]):
            dr.polygon(px(poly), outline=COLORS["ghost"], width=SS)
    for poly in _block_polys(ep["t_boxes"], block_xy, block_yaw):
        dr.polygon(px(poly), fill=COLORS["block"])
    (cx, cy), = px(pusher)
    rr = ep["pusher_r"] / (2 * lim) * n
    dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=COLORS["pusher"])
    return img.resize((PANEL, PANEL), Image.LANCZOS)


def _plot(ep: dict, t: int, width: int) -> Image.Image:
    """Coverage of both sides up to step ``t``, the 0.95 pass line and the hand-over step."""
    img = Image.new("RGB", (width, PLOT_H), COLORS["bg"])
    dr = ImageDraw.Draw(img)
    T = len(ep["gt_cov"]) - 1
    x0, x1, y0, y1 = 40, width - 12, 12, PLOT_H - 22

    def pt(i, v):
        return (x0 + (x1 - x0) * i / max(T, 1), y1 - (y1 - y0) * float(np.clip(v, 0, 1)))

    for v in (0.0, 0.5, 1.0):
        dr.line([pt(0, v), pt(T, v)], fill=COLORS["grid"], width=1)
        dr.text((6, pt(0, v)[1] - 6), f"{v:.1f}", fill=COLORS["text"])
    dr.line([pt(0, 0.95), pt(T, 0.95)], fill=COLORS["target"], width=1)
    h = ep["handover"]
    dr.line([pt(h, 0), pt(h, 1)], fill=COLORS["grid"], width=1)
    for key, col, lw in (("gt_cov", "physics", 4), ("wm_cov", "imagined", 2)):  # physics wider, so both show
        pts = [pt(i, ep[key][i]) for i in range(t + 1)]
        if len(pts) > 1:
            dr.line(pts, fill=COLORS[col], width=lw)
    dr.line([pt(t, 0), pt(t, 1)], fill=COLORS["text"], width=1)
    dr.text((x0, PLOT_H - 16), "coverage over the episode: physics (blue), imagined (orange), pass line 0.95 (green)",
            fill=COLORS["text"])
    return img


def frames(ep: dict) -> list[np.ndarray]:
    """All frames of the episode (uint8 arrays), one per state."""
    gt, wm = ep["gt_states"], ep["wm_poses"]
    out = []
    width = 2 * PANEL + 30
    for t in range(len(gt)):
        g, w = gt[t], wm[t]
        g_yaw, w_yaw = float(np.arctan2(g[7], g[6])), float(np.arctan2(w[5], w[4]))
        canvas = Image.new("RGB", (width, PANEL + 50 + PLOT_H), COLORS["bg"])
        dr = ImageDraw.Draw(canvas)
        canvas.paste(_table(ep, g[:2], g[4:6], g_yaw), (10, 30))
        canvas.paste(_table(ep, w[:2], w[2:4], w_yaw, ghost=(g[4:6], g_yaw)), (PANEL + 20, 30))
        phase = "context (real)" if t <= ep["handover"] else "imagined"
        dr.text((10, 8), f"Physics   coverage {ep['gt_cov'][t]:.2f}", fill=COLORS["physics"])
        dr.text((PANEL + 20, 8), f"World model ({phase})   coverage {ep['wm_cov'][t]:.2f}", fill=COLORS["imagined"])
        dr.text((10, PANEL + 34), f"{ep['policy']}  start state {ep['seed']}  step {t}/{len(gt) - 1}  "
                f"{ep['world_model']}  {ep['env_id']}", fill=COLORS["text"])
        canvas.paste(_plot(ep, t, width), (0, PANEL + 50))
        out.append(np.asarray(canvas))
    return out


def write(frames_: list[np.ndarray], out: Path, fps: int) -> None:
    """Write frames as .mp4, .gif or a folder of PNGs (decided by ``out``)."""
    suffix = out.suffix.lower()
    if suffix == ".mp4":
        try:
            import imageio.v2 as imageio
        except ImportError:
            sys.exit("writing .mp4 needs imageio with imageio-ffmpeg (pip install imageio imageio-ffmpeg); "
                     "or use .gif or a folder")
        h, w = frames_[0].shape[:2]
        pad = [(0, h % 2), (0, w % 2), (0, 0)]  # H.264 needs even sizes
        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
            for f in frames_:
                wr.append_data(np.pad(f, pad, mode="edge"))
    elif suffix == ".gif":
        ims = [Image.fromarray(f) for f in frames_]
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    else:
        out.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames_):
            Image.fromarray(f).save(out / f"frame_{i:04d}.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", type=Path, default=None,
                   help="A result JSON: take the task, protocol, horizon, velocity and world model from it.")
    p.add_argument("--world-model", default=None, help="World-model spec, as for modo-eval (default: from --result).")
    p.add_argument("--policy", required=True, help="A result row's policy name, e.g. expert_eps0.25.")
    p.add_argument("--policy-path", default=None, help="Checkpoint for a dp_* / bc_* / gbc_* row.")
    p.add_argument("--start-state", type=int, default=200_000, help="The episode's start state (seed).")
    p.add_argument("--env-id", default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--protocol", default=None, choices=["1.0", "v0.2", "matched", "v0"])
    p.add_argument("--velocity", default=None)
    p.add_argument("--fps", type=int, default=25, help="Frames per second (the simulation runs at 50 steps/s).")
    p.add_argument("--out", type=Path, default=Path("episode.mp4"), help=".mp4, .gif or a folder for PNG frames.")
    a = p.parse_args(argv)
    cfg = {"env_id": "ModoPushT-v0", "protocol": "1.0", "horizon": 150, "velocity": "diff", "world_model": None}
    if a.result:
        cfg.update(settings_from_result(a.result))
    for k in ("world_model", "env_id", "protocol", "horizon", "velocity"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if not cfg["world_model"]:
        p.error("--world-model is required (or a --result whose command records it)")
    ep = rollout(cfg["world_model"], policy_spec(a.policy, a.policy_path), a.start_state, cfg["env_id"],
                 int(cfg["horizon"]), cfg["protocol"], cfg["velocity"])
    fr = frames(ep)
    write(fr, a.out, a.fps)
    print(f"{len(fr)} frames -> {a.out}  (final coverage: physics {ep['gt_cov'][-1]:.3f}, "
          f"imagined {ep['wm_cov'][-1]:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
