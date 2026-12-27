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

Other pushing tasks: ``--env-id`` (ModoPushL-v0, ModoPushTPosts-v0, ModoPushU-v0, ModoPushTContact-v0,
ModoPushTGoal-v0) sets the scene and the task text; ModoPushTGoal-v0 also stores ``observation.goal``, the
episode's target pose (x, y, yaw).

LeRobot policies take every ``observation.*`` key as an input, so a policy trained on
this dataset also reads the privileged ``observation.environment_state``. Evaluate it
with ``obs_type="pixels_environment_state_agent_pos"`` (see ``modo_sim.integrations.lerobot``),
or pass ``--no-env-state`` for an image + pusher-position dataset, like LeRobot's PushT,
that matches the env's default ``obs_type="pixels_agent_pos"``.

Usage:
    pip install "lerobot[dataset]"
    python scripts/export_lerobot.py --src data/pusht_expert --repo-id clickpclick/modo-pusht-expert-lerobot
    # add --push to upload to the Hugging Face Hub (requires `hf auth login`)
    # add --no-env-state to leave out observation.environment_state
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from modo_sim.data import load_episode
from modo_sim.integrations.lerobot import (  # shared with the LeRobot env, so data and env agree
    ACTION_NAMES,
    ENV_STATE_NAMES,
    FPS,  # ModoPushT-v0 control rate (10 substeps x 2 ms)
    ROBOT_TYPE,
    STATE_NAMES,
)
from modo_sim.integrations.lerobot import TASK_DESCRIPTION as TASK
from modo_sim.physics.mujoco_backend import MujocoBackend

# Pushing tasks the exporter knows (issue #159). They share the 11-D state, the 2-D pusher action and the camera;
# the scene sets the obstacles, and ModoPushTGoal-v0 adds the episode's target pose as observation.goal.
TASKS = {
    "ModoPushT-v0": TASK,
    "ModoPushL-v0": "Push the L-shaped block into the target zone.",
    "ModoPushTPosts-v0": "Push the T-shaped block into the target zone, around the posts.",
    "ModoPushU-v0": "Push the U-shaped block into the target zone.",
    "ModoPushTContact-v0": "Push the T-shaped block into the target zone.",
    "ModoPushTGoal-v0": "Push the T-shaped block to the target pose shown.",
    "ModoPushTPatches-v0": "Push the T-shaped block into the target zone across the friction patches.",
    "ModoArmPushT-v0": "Push the T-shaped block into the target zone with the arm's pusher tip.",
}
# The arm task moves the same pusher tip through the SO-ARM100 arm's inverse kinematics; the others are the bare
# pusher. State and actions are the tip's in both cases.
ROBOT_TYPES = {"ModoArmPushT-v0": "so100_arm_pusher"}
GOAL_NAMES = ["target_x", "target_y", "target_yaw"]


def features(height: int, width: int, env_state: bool = True, goal: bool = False) -> dict:
    f32 = "float32"
    feats = {
        "observation.image": {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": f32, "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        "observation.environment_state": {
            "dtype": f32, "shape": (len(ENV_STATE_NAMES),), "names": list(ENV_STATE_NAMES),
        },
        "action": {"dtype": f32, "shape": (2,), "names": list(ACTION_NAMES["position"])},
        "action_delta": {"dtype": f32, "shape": (2,), "names": list(ACTION_NAMES["delta"])},
        "next.reward": {"dtype": f32, "shape": (1,), "names": None},
        "next.coverage": {"dtype": f32, "shape": (1,), "names": None},
        "next.success": {"dtype": "bool", "shape": (1,), "names": None},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }
    if not env_state:
        del feats["observation.environment_state"]
    if goal:
        feats["observation.goal"] = {"dtype": "float32", "shape": (3,), "names": GOAL_NAMES}
    return feats


def export(paths: list[Path], repo_id: str, root: Path | None, env_id: str = "ModoPushT-v0", env_state: bool = True):
    """Write ``paths`` (Modo episode files) as a LeRobot v3 dataset and return it."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # imported late: optional dependency

    from modo_sim.env import scene_path

    if env_id not in TASKS:
        raise ValueError(f"unknown task {env_id!r}; choose from {sorted(TASKS)}")
    if not paths:
        raise SystemExit("No episodes to export (expected chunk_*/episode_*.npz)")
    goal = env_id == "ModoPushTGoal-v0"
    first = load_episode(paths[0])
    h, w = first["rgb"].shape[1:3]
    ds = LeRobotDataset.create(repo_id=repo_id, fps=FPS, features=features(h, w, env_state, goal), root=root,
                               robot_type=ROBOT_TYPES.get(env_id, ROBOT_TYPE), use_videos=True)
    from modo_sim.physics.mujoco_backend import ARM_PUSH_T_SCENE_PATH

    # The arm's registered spec names no scene file (its class picks the arm scene).
    xml = ARM_PUSH_T_SCENE_PATH if env_id == "ModoArmPushT-v0" else scene_path(env_id)
    backend = MujocoBackend(xml_path=xml)
    task = TASKS[env_id]
    for i, path in enumerate(paths):
        ep = load_episode(path)
        T = len(ep["action"])
        pos_actions = backend.delta_to_position(ep["state"][:-1, :2], ep["action"])
        success = bool(ep["success"])
        target = None
        if goal:
            from modo_sim.bench.protocol import episode_target

            target = np.asarray(episode_target(env_id, int(ep["seed"])), dtype=np.float32)
        for t in range(T):
            last = t == T - 1
            frame = {
                "observation.image": ep["rgb"][t],
                "observation.state": ep["state"][t, :2].astype(np.float32),
                "action": pos_actions[t],
                "action_delta": ep["action"][t].astype(np.float32),
                "next.reward": np.array([ep["reward"][t]], dtype=np.float32),
                "next.coverage": np.array([ep["coverage"][t]], dtype=np.float32),
                "next.success": np.array([success and last], dtype=bool),
                "next.done": np.array([last], dtype=bool),
                "task": task,
            }
            if env_state:
                frame["observation.environment_state"] = ep["state"][t].astype(np.float32)
            if target is not None:
                frame["observation.goal"] = target
            ds.add_frame(frame)
        ds.save_episode()
        if (i + 1) % 50 == 0 or i + 1 == len(paths):
            print(f"  {i + 1}/{len(paths)} episodes", flush=True)
    ds.finalize()
    backend.close()
    # The writer leaves its (now empty) temporary image folders behind; drop them so the dataset is clean.
    images = Path(ds.root) / "images"
    if images.is_dir() and not any(p.is_file() for p in images.rglob("*")):
        shutil.rmtree(images)
    print(f"Wrote {len(paths)} episodes ({env_id}) to {ds.root}")
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True, help="Folder with chunk_*/episode_*.npz")
    p.add_argument("--repo-id", required=True, help="e.g. clickpclick/modo-pusht-expert-lerobot")
    p.add_argument("--root", type=Path, default=None, help="Local output folder (default: LeRobot cache)")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--no-env-state", action="store_true",
                   help="Leave out observation.environment_state (image + pusher position only).")
    p.add_argument("--env-id", choices=list(TASKS), default="ModoPushT-v0",
                   help="Task the episodes were recorded on (sets the scene, the task text and, for the goal task, "
                        "observation.goal).")
    p.add_argument("--push", action="store_true", help="Upload to the Hugging Face Hub when done.")
    args = p.parse_args()
    ds = export(sorted(args.src.glob("chunk_*/episode_*.npz"))[: args.max_episodes], args.repo_id, args.root,
                args.env_id, env_state=not args.no_env_state)
    if args.push:
        ds.push_to_hub(license="apache-2.0", tags=["modo", "push-t" if args.env_id == "ModoPushT-v0" else args.env_id, "mujoco", "LeRobot"])
        print(f"Pushed to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
