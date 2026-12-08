# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Convert Modo Push-T episodes (``.npz`` chunks) into a LeRobot v3 dataset.

LeRobot is Hugging Face's standard library and data format for robot learning;
exporting to it lets anyone train LeRobot policies (Diffusion Policy, ACT, ...)
on Modo data without custom loaders.

Per frame the dataset stores:

* ``observation.image``             128x128 RGB from ``top_cam`` (MP4 video)
* ``observation.state``             pusher x, y (the "agent position", as in LeRobot's PushT)
* ``observation.environment_state`` full 11-D Modo state (pusher, T-block pose and velocities)
* ``action``                        absolute pusher target, normalised to [-1, 1]
                                    (``ModoPushT-v0`` with ``action_mode="position"``)
* ``action_delta``                  the original delta action (``action_mode="delta"``)
* ``next.reward``, ``next.coverage``, ``next.success``, ``next.done``

The last observation of each episode (after the final action) is dropped, as LeRobot
pairs every observation with the action taken from it.

Usage:
    pip install "lerobot[dataset]"
    python scripts/export_lerobot.py --src data/pusht_expert --repo-id clickpclick/modo-pusht-expert-lerobot
    # add --push to upload to the Hugging Face Hub (requires `hf auth login`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from modo_sim.data import load_episode
from modo_sim.physics.mujoco_backend import MujocoBackend

FPS = 50  # ModoPushT-v0 control rate (10 substeps x 2 ms)
TASK = "Push the T-shaped block into the target zone."


def features(height: int, width: int) -> dict:
    f32 = "float32"
    return {
        "observation.image": {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": f32, "shape": (2,), "names": ["pusher_x", "pusher_y"]},
        "observation.environment_state": {
            "dtype": f32, "shape": (11,),
            "names": ["pusher_x", "pusher_y", "pusher_vx", "pusher_vy", "t_x", "t_y",
                      "t_cos_yaw", "t_sin_yaw", "t_vx", "t_vy", "t_wz"],
        },
        "action": {"dtype": f32, "shape": (2,), "names": ["target_x", "target_y"]},
        "action_delta": {"dtype": f32, "shape": (2,), "names": ["dx", "dy"]},
        "next.reward": {"dtype": f32, "shape": (1,), "names": None},
        "next.coverage": {"dtype": f32, "shape": (1,), "names": None},
        "next.success": {"dtype": "bool", "shape": (1,), "names": None},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True, help="Folder with chunk_*/episode_*.npz")
    p.add_argument("--repo-id", required=True, help="e.g. clickpclick/modo-pusht-expert-lerobot")
    p.add_argument("--root", type=Path, default=None, help="Local output folder (default: LeRobot cache)")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--push", action="store_true", help="Upload to the Hugging Face Hub when done.")
    args = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # imported late: optional dependency

    paths = sorted(args.src.glob("chunk_*/episode_*.npz"))[: args.max_episodes]
    if not paths:
        raise SystemExit(f"No episodes under {args.src}/chunk_*/")
    first = load_episode(paths[0])
    h, w = first["rgb"].shape[1:3]

    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, features=features(h, w), root=args.root,
                               robot_type="modo_pusher", use_videos=True)
    backend = MujocoBackend()
    for i, path in enumerate(paths):
        ep = load_episode(path)
        T = len(ep["action"])
        pos_actions = backend.delta_to_position(ep["state"][:-1, :2], ep["action"])
        success = bool(ep["success"])
        for t in range(T):
            last = t == T - 1
            ds.add_frame({
                "observation.image": ep["rgb"][t],
                "observation.state": ep["state"][t, :2].astype(np.float32),
                "observation.environment_state": ep["state"][t].astype(np.float32),
                "action": pos_actions[t],
                "action_delta": ep["action"][t].astype(np.float32),
                "next.reward": np.array([ep["reward"][t]], dtype=np.float32),
                "next.coverage": np.array([ep["coverage"][t]], dtype=np.float32),
                "next.success": np.array([success and last], dtype=bool),
                "next.done": np.array([last], dtype=bool),
                "task": TASK,
            })
        ds.save_episode()
        if (i + 1) % 50 == 0 or i + 1 == len(paths):
            print(f"  {i + 1}/{len(paths)} episodes", flush=True)
    ds.finalize()
    backend.close()
    print(f"Wrote {len(paths)} episodes to {ds.root}")
    if args.push:
        ds.push_to_hub(license="apache-2.0", tags=["modo", "push-t", "mujoco", "LeRobot"])
        print(f"Pushed to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
