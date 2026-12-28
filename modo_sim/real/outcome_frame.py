# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Outcome of an episode from its final top-down frame (issue #423). [EXPERIMENTAL]

Labs running the Real Push-T Protocol may only have video. :func:`outcome` reads the T pose from one frame with the
standard pose reader (``modo_sim.bench.pose_reader``: Modo's 128 x 128 overhead view, blue block) and scores it with
the task's own rule: coverage of the goal T by the block at that pose (``MujocoBackend.coverage_from_pose``) and
success at the task's threshold (``modo_sim.bench.metrics.success_coverage``).

:func:`error_report` measures it on rendered frames with known poses: half the poses near the goal, where coverage
decides success, half anywhere on the table. A real camera's frame must first look like Modo's view (for a photo,
``modo_sim.real.photo_start`` rectifies and recolours it, issue #415).

    python -m modo_sim.real.outcome_frame final_frame.png
    python -m modo_sim.real.outcome_frame --report 40 --out outcome_frame_report.json
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from modo_sim.bench import pose_reader as pr

ENV_ID = "ModoPushT-v0"


@functools.lru_cache(maxsize=4)
def _backend(env_id: str):
    import modo_sim.env  # noqa: F401
    from modo_sim.env import scene_path
    from modo_sim.physics.mujoco_backend import MujocoBackend

    xml = scene_path(env_id)
    return MujocoBackend(xml_path=xml) if xml else MujocoBackend()


def outcome(frame: np.ndarray, env_id: str = ENV_ID) -> dict[str, Any]:
    """T pose read from ``frame``, the goal coverage at that pose and success by the task's rule."""
    from modo_sim.bench.metrics import success_coverage

    x, y, yaw = pr.read_t(np.asarray(frame))
    if not np.isfinite([x, y, yaw]).all():
        return {"t_x": None, "t_y": None, "t_yaw": None, "coverage": None, "success": None, "found": False}
    cov = float(_backend(env_id).coverage_from_pose(np.array([x, y]), float(yaw))[0])
    return {"t_x": float(x), "t_y": float(y), "t_yaw": float(yaw), "coverage": cov,
            "success": bool(cov >= success_coverage(env_id)), "found": True}


def error_report(n: int = 40, seed: int = 0, env_id: str = ENV_ID, near_goal: float = 0.5) -> dict[str, Any]:
    """Coverage error and success agreement on ``n`` rendered frames with known poses (a share ``near_goal`` drawn
    within 3 cm and 0.3 rad of the goal, the rest anywhere a reset can put the block)."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401
    from modo_sim.bench.metrics import success_coverage

    rng = np.random.default_rng(seed)
    env = gym.make(env_id, obs_mode="rgb_state").unwrapped
    thr = success_coverage(env_id)
    rows = []
    try:
        for k in range(n):
            if k < round(near_goal * n):
                x, y, yaw = rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(-0.3, 0.3)
            else:
                x, y, yaw = rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), rng.uniform(-np.pi, np.pi)
            pose = {"t_x": x, "t_y": y, "t_yaw": yaw, "pusher_x": 0.27, "pusher_y": 0.27}
            obs, info = env.reset(seed=k, options={"start_pose": pose})
            true_cov = float(info["coverage"])
            got = outcome(obs["rgb"], env_id)
            rows.append({"true_coverage": true_cov, "read_coverage": got["coverage"],
                         "true_success": bool(true_cov >= thr), "read_success": got["success"],
                         "near_goal": bool(k < round(near_goal * n))})
    finally:
        env.close()
    found = [r for r in rows if r["read_coverage"] is not None]
    err = np.abs([r["read_coverage"] - r["true_coverage"] for r in found])
    agree = [r["read_success"] == r["true_success"] for r in found]
    return {"env_id": env_id, "frames": n, "seed": seed, "found": len(found),
            "coverage_abs_error": {"median": float(np.median(err)), "p95": float(np.percentile(err, 95)),
                                   "max": float(err.max())},
            "success_agreement": float(np.mean(agree)),
            "success_disagreements": [r for r in found if r["read_success"] != r["true_success"]],
            "per_frame": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m modo_sim.real.outcome_frame", description=__doc__.splitlines()[0])
    p.add_argument("frame", nargs="?", type=Path, help="a 128 x 128 top-down frame (PNG or JPEG)")
    p.add_argument("--env-id", default=ENV_ID)
    p.add_argument("--report", type=int, default=None, metavar="N", help="error report on N rendered frames")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    if a.report is not None:
        res = error_report(a.report, a.seed, a.env_id)
        if a.out is not None:
            from modo_sim.bench.resume import write_json

            write_json(a.out, res, indent=2, newline=True)
        print(json.dumps({k: res[k] for k in ("frames", "found", "coverage_abs_error", "success_agreement")}))
        return 0
    if a.frame is None:
        p.error("give a frame or --report N")
    from PIL import Image

    res = outcome(np.asarray(Image.open(a.frame).convert("RGB")), a.env_id)
    print(json.dumps(res))
    return 0 if res["found"] else 1


if __name__ == "__main__":
    sys.exit(main())
