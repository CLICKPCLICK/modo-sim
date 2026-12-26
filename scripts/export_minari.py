# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Convert Modo episodes into a Farama Minari dataset (offline RL format).

    pip install "minari[hdf5]"
    python scripts/export_minari.py --data data/pusht_random --dataset-id modo/pusht-random-v0
    python scripts/export_minari.py --data data/pusht_expert --dataset-id modo/pusht-expert-v0 --with-frames

Input: a folder of Modo episodes as ``training/generate_dataset.py`` writes them (``chunk_*/episode_*.npz`` with
``state``, ``action``, ``reward``, ``success`` and optionally ``rgb``; ``metadata.json`` gives the task).
Output: a local Minari dataset (under ``$MINARI_DATASETS_PATH``, default ``~/.minari/datasets``), loadable with
``minari.load_dataset(dataset_id)``. Nothing is uploaded; publishing is the owner's decision
(``minari upload`` or the Hugging Face integration).

Mapping, per episode of T steps:

* ``observations``: dicts as the task returns them. ``state``: the T+1 11-D states (pusher x, y, vx, vy, block x,
  y, cos, sin, vx, vy, yaw rate), as with ``gym.make(env_id, obs_mode="state")``; with ``--with-frames`` also
  ``rgb``, the 128x128 top-camera frames, as with ``obs_mode="rgb_state"`` (stored exactly; ``--jpeg`` stores
  them JPEG-compressed, smaller but lossy).
* ``actions``: the T delta actions in [-1, 1]^2 (1.0 moves the pusher target 2 cm), ``action_mode="delta"``.
* ``rewards``: the stored per-step rewards (zeros if an old file has none).
* ``terminations``: True at the last step of a successful episode (coverage reached the success threshold);
  ``truncations``: True at the last step of every other episode (the time limit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def episodes(data: Path, max_episodes: int | None = None) -> list[Path]:
    paths = sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]
    if not paths:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    return paths


def task_of(data: Path, default: str = "ModoPushT-v0") -> str:
    meta = Path(data) / "metadata.json"
    if meta.exists():
        try:
            return json.loads(meta.read_text()).get("env_id", default) or default
        except ValueError:
            pass
    return default


def to_buffer(path: Path, with_frames: bool = False):
    """One Modo episode file -> a ``minari`` EpisodeBuffer."""
    from minari.data_collector.episode_buffer import EpisodeBuffer

    with np.load(path) as z:
        state = z["state"].astype(np.float32)
        action = z["action"].astype(np.float32)
        T = len(action)
        if len(state) != T + 1:
            raise ValueError(f"{path}: {len(state)} states for {T} actions (expected T+1)")
        reward = z["reward"].astype(np.float64) if "reward" in z.files else np.zeros(T)
        success = bool(z["success"]) if "success" in z.files else False
        seed = int(z["seed"]) if "seed" in z.files else None
        obs = {"rgb": z["rgb"].astype(np.uint8), "state": state} if with_frames else {"state": state}
        if with_frames and "rgb" not in z.files:
            raise ValueError(f"{path} has no frames; export without --with-frames")
    term = np.zeros(T, bool)
    trunc = np.zeros(T, bool)
    (term if success else trunc)[-1] = True
    return EpisodeBuffer(seed=seed, observations=obs, actions=action, rewards=list(reward),
                         terminations=list(term), truncations=list(trunc))


def export(data: str | Path, dataset_id: str, with_frames: bool = False, max_episodes: int | None = None,
           env_id: str | None = None, author: str = "Priyanshu Yadav", description: str | None = None,
           data_format: str = "hdf5", jpeg: bool = False):
    """Write the Minari dataset and return it (a ``minari.MinariDataset``)."""
    import gymnasium as gym
    import minari

    import modo_sim  # noqa: F401  (registers the tasks)

    data = Path(data)
    env_id = env_id or task_of(data)
    env = gym.make(env_id, obs_mode="rgb_state" if with_frames else "state", action_mode="delta")
    try:
        buffers = [to_buffer(p, with_frames) for p in episodes(data, max_episodes)]
        return minari.create_dataset_from_buffers(
            dataset_id=dataset_id, buffer=buffers, env=env, algorithm_name=f"modo-sim {data.name}",
            author=author, code_permalink="https://github.com/CLICKPCLICK/modo-sim/blob/main/scripts/export_minari.py",
            observation_space=env.observation_space, action_space=env.action_space, data_format=data_format,
            jpeg_encoding=jpeg,
            description=description or (f"Modo {env_id} episodes from {data.name}, exported from the Modo format "
                                        "(https://github.com/CLICKPCLICK/modo-sim). Delta actions in [-1, 1]^2 "
                                        "(1.0 = 2 cm); observations are the 11-D state"
                                        + (" and the 128x128 top-camera frame." if with_frames else ".")))
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder with chunk_*/episode_*.npz")
    p.add_argument("--dataset-id", required=True, help="namespace/name-vN, e.g. modo/pusht-random-v0")
    p.add_argument("--with-frames", action="store_true", help="include the 128x128 frames (much larger)")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--env-id", default=None, help="task (default: from metadata.json, else ModoPushT-v0)")
    p.add_argument("--jpeg", action="store_true",
                   help="store frames JPEG-compressed (smaller, lossy); default: exact frames")
    p.add_argument("--data-format", choices=["hdf5", "arrow"], default="hdf5",
                   help="Minari storage: hdf5 (needs minari[hdf5]) or arrow (needs pyarrow)")
    a = p.parse_args(argv)
    try:
        import minari  # noqa: F401
    except ImportError:
        print("error: pip install minari")
        return 1
    ds = export(a.data, a.dataset_id, a.with_frames, a.max_episodes, a.env_id, data_format=a.data_format, jpeg=a.jpeg)
    print(f"wrote Minari dataset {a.dataset_id}: {ds.total_episodes} episodes, {ds.total_steps} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
