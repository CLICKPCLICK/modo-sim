# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dataset collection for ModoPushT-v0.

Two data sources:

* ``RandomInteractionPolicy``: scripted, varied pushing that keeps the T-block in
  view and in contact. This is the kind of data world models are trained on.
* ``PushTExpert`` (see ``modo_sim.experts``): solved demonstrations, for imitation
  learning.

* ``collect_expert_branches``: short branches with perturbed expert actions, started from states the expert
  visits, so a world model sees how the block responds to actions near the expert's.

Each episode is saved as one compressed ``.npz`` file, 1,000 per ``chunk_XXX``
sub-folder (see ``episode_path``), with these arrays:

======================  ===============  =========================================
key                     shape            meaning
======================  ===============  =========================================
``rgb``                 (T+1, H, W, 3)   overhead camera frames, uint8
``state``               (T+1, 11)        state observation (see README)
``action``              (T, 2)           actions in [-1, 1]
``reward``              (T,)             rewards
``coverage``            (T,)             target coverage after each step
``success``             ()               whether the episode reached the goal
``seed``                ()               the reset seed (episodes are reproducible)
======================  ===============  =========================================

Branch episodes have the same arrays (``seed`` is the reset seed of the expert episode they branch from) plus
``branch_start`` (the expert step the branch starts at) and ``branch_index``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

import modo_sim.env  # noqa: F401  # Registers "ModoPushT-v0"


class RandomInteractionPolicy:
    """Scripted random pushing that keeps the block in view and in contact.

    The policy follows a queue of waypoints. When the queue is empty it draws one of:

    * a **push** (probability ``p_push``): pick a random goal near the middle of the
      table, go behind the block (opposite the goal), then drive through the block
      towards the goal. This moves the block around while keeping it in view;
    * a **poke** (probability ``p_poke``): a random point on or near the block;
    * a **wander**: a random point anywhere in the workspace.

    Pushes run at ``push_speed`` (a fraction of full speed) so the block is shoved
    gently rather than knocked across the table. Actions steer towards the current
    waypoint, with Gaussian noise added.
    """

    def __init__(
        self,
        backend: Any,
        rng: np.random.Generator,
        p_push: float = 0.7,
        p_poke: float = 0.2,
        goal_radius: float = 0.10,
        hold_steps: tuple[int, int] = (6, 20),
        noise: float = 0.15,
        push_speed: float = 0.35,
    ) -> None:
        self.b = backend
        self.rng = rng
        self.p_push = p_push
        self.p_poke = p_poke
        self.goal_radius = goal_radius
        self.hold_steps = hold_steps
        self.noise = noise
        self.push_speed = push_speed
        self._queue: list[tuple[np.ndarray, int, float]] = []
        self._waypoint = np.zeros(2)
        self._speed = 1.0
        self._left = 0

    def _hold(self) -> int:
        return int(self.rng.integers(self.hold_steps[0], self.hold_steps[1] + 1))

    def _plan(self) -> None:
        t_xy, _, _ = self.b.get_t_block_state()
        lim = self.b.workspace_limit - 0.02
        u = self.rng.random()
        if u < self.p_push:
            ang = self.rng.uniform(-np.pi, np.pi)
            goal = self.goal_radius * np.sqrt(self.rng.random()) * np.array([np.cos(ang), np.sin(ang)])
            direction = goal - t_xy
            dist = float(np.linalg.norm(direction))
            direction = direction / dist if dist > 1e-6 else np.array([1.0, 0.0])
            behind = t_xy - 0.14 * direction + 0.02 * self.rng.standard_normal(2)
            # The pusher stops behind the goal, so the block (ahead of it) lands on the goal.
            self._queue = [(behind, self._hold(), 1.0), (goal - 0.09 * direction, self._hold() + 10, self.push_speed)]
            # If the straight path to the stand-off point passes through the block,
            # go round it on the pusher's side first instead of shoving it away.
            pusher = np.asarray(self.b.get_proprio_state()[:2], dtype=np.float64)
            seg = behind - pusher
            f = float(np.clip(np.dot(t_xy - pusher, seg) / max(float(np.dot(seg, seg)), 1e-9), 0.0, 1.0))
            if np.linalg.norm(pusher + f * seg - t_xy) < 0.13:
                perp = np.array([-direction[1], direction[0]])
                side = 1.0 if np.dot(pusher - t_xy, perp) >= 0 else -1.0
                around = t_xy + 0.17 * side * perp - 0.05 * direction
                self._queue.insert(0, (around, self._hold(), 1.0))
        elif u < self.p_push + self.p_poke:
            ang = self.rng.uniform(-np.pi, np.pi)
            r = 0.10 * np.sqrt(self.rng.random())
            self._queue = [(t_xy + r * np.array([np.cos(ang), np.sin(ang)]), self._hold(), self.push_speed)]
        else:
            self._queue = [(self.rng.uniform(-lim, lim, size=2), self._hold(), 1.0)]
        self._queue = [(np.clip(w, -lim, lim), n, v) for w, n, v in self._queue]

    def __call__(self, obs: Any = None) -> np.ndarray:
        if self._left <= 0:
            if not self._queue:
                self._plan()
            self._waypoint, self._left, self._speed = self._queue.pop(0)
        self._left -= 1
        pusher = np.asarray(self.b.get_proprio_state()[:2], dtype=np.float64)
        steer = (self._waypoint - pusher) / self.b.action_scale
        action = np.clip(steer, -self._speed, self._speed) + self.noise * self.rng.standard_normal(2)
        return np.clip(action, -1.0, 1.0).astype(np.float32)


@dataclass
class EpisodeStats:
    seed: int
    steps: int
    success: bool
    final_coverage: float
    contact_fraction: float
    path: str


def collect_episode(
    seed: int,
    policy: str = "random",
    max_steps: int = 200,
    out_dir: str | Path | None = None,
    env_kwargs: dict[str, Any] | None = None,
    env_id: str = "ModoPushT-v0",
) -> tuple[dict[str, np.ndarray], EpisodeStats]:
    """Run one episode with ``policy`` ("random" or "expert") and optionally save it.

    The episode is fully determined by ``seed``. ``contact_fraction`` is the share
    of steps in which the block moved by more than 1 mm.
    """
    from modo_sim.experts import PushTExpert

    env = gym.make(env_id, obs_mode="rgb_state", max_episode_steps=max_steps, **(env_kwargs or {}))
    try:
        obs, info = env.reset(seed=seed)
        backend = env.unwrapped.backend
        if policy == "random":
            act = RandomInteractionPolicy(backend, np.random.default_rng(seed + 1_000_003))
        elif policy == "expert" and env_id == "ModoInsert-v0":
            from modo_sim.env.insert import InsertExpert   # the insertion task's own expert (fast feedback control)

            act = InsertExpert(env)
        elif policy == "expert":
            act = PushTExpert(backend)
        else:
            raise ValueError(f"policy must be 'random' or 'expert', got {policy!r}.")

        rgb, state, actions, rewards, coverage = [obs["rgb"]], [obs["state"]], [], [], []
        moved = 0
        while True:
            a = act(obs)
            prev_t = obs["state"][4:6].copy()
            obs, r, terminated, truncated, info = env.step(a)
            moved += int(np.linalg.norm(obs["state"][4:6] - prev_t) > 1e-3)
            rgb.append(obs["rgb"])
            state.append(obs["state"])
            actions.append(a)
            rewards.append(r)
            coverage.append(info["coverage"])
            if terminated or truncated:
                break
    finally:
        env.close()

    episode = {
        "rgb": np.stack(rgb).astype(np.uint8),
        "state": np.stack(state).astype(np.float32),
        "action": np.stack(actions).astype(np.float32),
        "reward": np.asarray(rewards, dtype=np.float32),
        "coverage": np.asarray(coverage, dtype=np.float32),
        "success": np.asarray(bool(info["is_success"])),
        "seed": np.asarray(seed, dtype=np.int64),
    }
    path = ""
    if out_dir is not None:
        path = str(episode_path(out_dir, seed))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **episode)
    stats = EpisodeStats(
        seed=seed,
        steps=len(actions),
        success=bool(info["is_success"]),
        final_coverage=float(info["coverage"]),
        contact_fraction=moved / max(len(actions), 1),
        path=path,
    )
    return episode, stats


def _expert_actions(env, steps: int) -> list[np.ndarray]:
    """Run the scripted expert from the env's current (just reset) state; return the actions it took."""
    from modo_sim.experts import PushTExpert

    expert = PushTExpert(env.unwrapped.backend)
    obs, actions = None, []
    for _ in range(steps):
        a = np.asarray(expert(obs), np.float32)
        obs, _, terminated, _, _ = env.step(a)
        actions.append(a)
        if terminated:
            break
    return actions


def branch_starts(n_expert_steps: int, n_branches: int, rng: np.random.Generator) -> np.ndarray:
    """``n_branches`` distinct expert steps in [0, n_expert_steps) to branch from, sorted (all if fewer)."""
    k = min(n_branches, n_expert_steps)
    return np.sort(rng.choice(n_expert_steps, size=k, replace=False))


def collect_expert_branches(
    seed: int,
    n_branches: int = 10,
    branch_len: int = 15,
    noise: float = 0.3,
    expert_steps: int = 300,
    out_dir: str | Path | None = None,
    first_id: int | None = None,
    env_id: str = "ModoPushT-v0",
) -> list[tuple[dict[str, np.ndarray], EpisodeStats]]:
    """Short branches of perturbed expert actions, started from states the scripted expert visits.

    1. The expert runs from ``reset(seed)`` for up to ``expert_steps`` steps (it stops when it succeeds).
    2. ``n_branches`` distinct steps of that run are drawn (generator seeded with ``seed``).
    3. For each, the episode is reset with ``seed`` and the expert's actions are replayed up to that step, so
       the branch starts from exactly the state the expert visited. Then, for ``branch_len`` steps, a freshly
       planning expert gives an action, Gaussian noise of standard deviation ``noise`` is added to it, and the
       result is clipped to [-1, 1].

    Each branch is one episode in the usual format (``branch_len`` actions, ``branch_len + 1`` frames), saved as
    ``episode_path(out_dir, first_id + j)``; ``first_id`` defaults to ``seed * n_branches``. Everything is fixed
    by ``seed`` and the settings.
    """
    from modo_sim.experts import PushTExpert

    first_id = seed * n_branches if first_id is None else first_id
    probe = gym.make(env_id, obs_mode="state", max_episode_steps=10**9)
    try:
        probe.reset(seed=seed)
        plan = _expert_actions(probe, expert_steps)
    finally:
        probe.close()
    rng = np.random.default_rng([seed, 7_000_017])
    starts = branch_starts(len(plan), n_branches, rng)
    out = []
    env = gym.make(env_id, obs_mode="rgb_state", max_episode_steps=10**9)
    try:
        for j, k in enumerate(starts):
            obs, info = env.reset(seed=seed)
            for a in plan[:k]:
                obs, *_ = env.step(a)
            expert = PushTExpert(env.unwrapped.backend)
            noise_rng = np.random.default_rng([seed, int(k), j, 7_000_019])
            rgb, state, actions, rewards, coverage = [obs["rgb"]], [obs["state"]], [], [], []
            moved = 0
            for _ in range(branch_len):
                a = np.clip(np.asarray(expert(obs), np.float64) + noise * noise_rng.standard_normal(2), -1, 1)
                a = a.astype(np.float32)
                prev_t = obs["state"][4:6].copy()
                obs, r, _, _, info = env.step(a)
                moved += int(np.linalg.norm(obs["state"][4:6] - prev_t) > 1e-3)
                rgb.append(obs["rgb"])
                state.append(obs["state"])
                actions.append(a)
                rewards.append(r)
                coverage.append(info["coverage"])
            episode = {
                "rgb": np.stack(rgb).astype(np.uint8),
                "state": np.stack(state).astype(np.float32),
                "action": np.stack(actions).astype(np.float32),
                "reward": np.asarray(rewards, dtype=np.float32),
                "coverage": np.asarray(coverage, dtype=np.float32),
                "success": np.asarray(bool(info["is_success"])),
                "seed": np.asarray(seed, dtype=np.int64),
                "branch_start": np.asarray(int(k), dtype=np.int64),
                "branch_index": np.asarray(j, dtype=np.int64),
            }
            path = ""
            if out_dir is not None:
                path = str(episode_path(out_dir, first_id + j))
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **episode)
            out.append((episode, EpisodeStats(seed=first_id + j, steps=branch_len, success=bool(info["is_success"]),
                                              final_coverage=float(info["coverage"]),
                                              contact_fraction=moved / max(branch_len, 1), path=path)))
    finally:
        env.close()
    return out


EPISODES_PER_CHUNK = 1000


def episode_path(out_dir: str | Path, seed: int) -> Path:
    """Where episode ``seed`` is stored: ``out_dir/chunk_XXX/episode_XXXXXX.npz``.

    Episodes are grouped 1,000 per sub-folder because the Hugging Face Hub allows
    at most 10,000 files per folder.
    """
    return Path(out_dir) / f"chunk_{seed // EPISODES_PER_CHUNK:03d}" / f"episode_{seed:06d}.npz"


def load_episode(path: str | Path) -> dict[str, np.ndarray]:
    """Load one saved episode as a dict of arrays."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


MANIFEST_NAME = "manifest.json"


def episode_files(out_dir: str | Path) -> list[Path]:
    """Every episode file of a dataset folder (``chunk_*/episode_*.npz``), sorted."""
    return sorted(Path(out_dir).glob("chunk_*/episode_*.npz"))


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir: str | Path) -> dict:
    """Write ``manifest.json``: the SHA-256 and size of every episode file, keyed by its path in the folder."""
    out_dir = Path(out_dir)
    files = {f.relative_to(out_dir).as_posix(): {"sha256": _sha256(f), "bytes": f.stat().st_size}
             for f in episode_files(out_dir)}
    manifest = {"version": 1, "algorithm": "sha256", "num_files": len(files), "files": files}
    import json

    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=0, sort_keys=True))
    return manifest


def verify_manifest(out_dir: str | Path) -> list[str]:
    """Problems found by checking every episode file against ``manifest.json`` (empty when all match).

    A file listed but missing, a file whose size or hash differs, and an episode file not listed are each
    reported. A folder without a manifest gives one problem. Datasets without a manifest still load as before:
    nothing else reads it.
    """
    import json

    out_dir = Path(out_dir)
    path = out_dir / MANIFEST_NAME
    if not path.exists():
        return [f"no {MANIFEST_NAME} in {out_dir} (create one with --write)"]
    try:
        listed = json.loads(path.read_text())["files"]
    except (ValueError, KeyError) as e:
        return [f"{MANIFEST_NAME} is not readable: {e}"]
    problems = []
    for rel, info in sorted(listed.items()):
        f = out_dir / rel
        if not f.exists():
            problems.append(f"missing: {rel}")
        elif f.stat().st_size != info["bytes"]:
            problems.append(f"size differs: {rel} ({f.stat().st_size} bytes, manifest {info['bytes']})")
        elif _sha256(f) != info["sha256"]:
            problems.append(f"checksum differs: {rel}")
    for f in episode_files(out_dir):
        if f.relative_to(out_dir).as_posix() not in listed:
            problems.append(f"not in the manifest: {f.relative_to(out_dir).as_posix()}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """``python -m modo_sim.data verify DIR [--write]``: check (or create) a dataset's checksum manifest."""
    import argparse

    p = argparse.ArgumentParser(prog="python -m modo_sim.data", description="Dataset checksum manifest.")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="Check every episode file against manifest.json.")
    v.add_argument("dir", type=Path)
    v.add_argument("--write", action="store_true", help="Create or replace manifest.json from the files now present.")
    a = p.parse_args(argv)
    if a.write:
        m = write_manifest(a.dir)
        print(f"wrote {a.dir / MANIFEST_NAME}: {m['num_files']} episode files")
        return 0
    problems = verify_manifest(a.dir)
    for line in problems:
        print(line)
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        return 1
    print(f"OK: {len(episode_files(a.dir))} episode files match {MANIFEST_NAME}")
    return 0


__all__ = ["RandomInteractionPolicy", "EpisodeStats", "branch_starts", "collect_episode", "collect_expert_branches",
           "load_episode", "episode_path", "episode_files", "write_manifest", "verify_manifest"]


if __name__ == "__main__":
    import sys

    sys.exit(main())
