# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Goal-conditioned behaviour cloning for ``ModoPushTGoal-v0`` (policy kind ``gbc``) and the ``goal`` track pool.

A goal-conditioned BC policy sees the 11-D state and the episode's target pose ``(x, y, cos yaw, sin yaw)``
(15 inputs) and predicts the delta action. Like the Push-U pool, the track's checkpoints are not downloaded:
``build_pool`` collects scripted-expert demonstrations with random targets from training start states
(``first_seed`` on, never the benchmark's dev or test start states), trains one MLP deterministically on one CPU
thread, and saves snapshots after a few epoch counts as policies of graded quality.

    python -m modo_sim.bench.goal_pool --out ~/.cache/modo-sim/goal_pool

In the benchmark the policy gets each episode's target through ``set_target`` (called by
``modo_sim.bench.protocol.reset_policy``); on a fixed-target task it uses the scene's own target.
"""

from __future__ import annotations

from typing import Any

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from modo_sim.bench.policies import Policy, _file_sha256
from modo_sim.physics.mujoco_backend import MujocoBackend

ENV_ID = "ModoPushTGoal-v0"
DEFAULTS: dict[str, Any] = {"episodes": 40, "first_seed": 0, "max_steps": 300, "epochs": (5, 20, 60, 200), "seed": 0,
            "batch": 256, "lr": 1e-3}


def goal_features(target) -> np.ndarray:
    """Target pose (x, y, yaw) -> (x, y, cos yaw, sin yaw)."""
    x, y, yaw = (float(v) for v in target)
    return np.array([x, y, np.cos(yaw), np.sin(yaw)], np.float32)


class GoalBCPolicy(Policy):
    """A goal-conditioned BC MLP (state + target -> delta action), turned into the position target it commands."""

    def __init__(self, path: Path | str) -> None:
        from modo_sim.checkpoints import safe_load
        from modo_sim.policies.bc import MLPPolicy

        path = Path(path)
        ck = safe_load(path, map_location="cpu")
        sd = ck["state_dict"]
        self.model = MLPPolicy(sd["obs_mean"].shape[0], 2)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()
        xy, yaw = self.b.get_target_pose()
        self.default_goal = goal_features((xy[0], xy[1], yaw))
        self.goal = self.default_goal

    def reset(self, seed: int) -> None:
        """New episode: back to the scene's own target until ``set_target`` gives the episode's."""
        self.goal = self.default_goal

    def set_target(self, target) -> None:
        self.goal = goal_features(target)

    def __call__(self, history):
        s = np.asarray(history[-1], np.float32)
        with torch.no_grad():
            delta = self.model(torch.from_numpy(np.concatenate([s, self.goal]))[None])[0].numpy()
        delta = np.clip(delta, -1, 1).astype(np.float64)
        target = s[:2].astype(np.float64) + delta * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


def default_cache() -> Path:
    return Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim")) / "goal_pool"


def collect_demos(episodes: int, first_seed: int = 0, max_steps: int = 300, max_tries: int | None = None) -> list[dict]:
    """Successful scripted-expert episodes with random targets: ``{"seed", "states" (T, 15), "actions" (T, 2)}``.

    ``states`` holds the 11-D state followed by the goal features, the policy's input.
    """
    import gymnasium as gym

    import modo_sim  # noqa: F401  # registers the tasks
    from modo_sim.bench.policies import ExpertPolicy, to_delta
    from modo_sim.bench.protocol import reset_policy

    max_tries = max_tries or 3 * episodes
    pol = ExpertPolicy(0.0)
    env: Any = gym.make(ENV_ID, obs_mode="state", action_mode="delta").unwrapped
    demos: list[dict] = []
    try:
        for seed in range(first_seed, first_seed + max_tries):
            if len(demos) == episodes:
                break
            obs, _ = env.reset(seed=seed)
            xy, yaw = env.backend.get_target_pose()
            target = (float(xy[0]), float(xy[1]), float(yaw))
            reset_policy(pol, seed, target)
            g = goal_features(target)
            states, actions, solved = [obs["state"]], [], False
            for _ in range(max_steps):
                d = to_delta(pol(states), states[-1][:2], env.backend)
                obs, _, terminated, _, info = env.step(d)
                actions.append(d)
                states.append(obs["state"])
                if terminated or info.get("is_success"):
                    solved = True
                    break
            if solved:
                S = np.array(states[:-1], np.float32)
                demos.append({"seed": seed, "states": np.concatenate([S, np.repeat(g[None], len(S), 0)], 1),
                              "actions": np.array(actions, np.float32)})
    finally:
        env.close()
    if len(demos) < episodes:
        raise RuntimeError(f"the expert solved only {len(demos)} of {max_tries} start states from {first_seed}")
    return demos


def checkpoint_name(epoch: int) -> str:
    return f"gbc_pushtgoal_ep{epoch}.pt"


def build_pool(out_dir: Path | str | None = None, verbose: bool = True, **overrides) -> list[Path]:
    """The goal track's checkpoints, made once per setting and then reused from ``out_dir``."""
    from modo_sim.bench.pushu_pool import settings_key, train_bc

    settings = {**DEFAULTS, **overrides}
    settings["epochs"] = tuple(sorted(int(e) for e in settings["epochs"]))
    folder = Path(out_dir or default_cache()) / settings_key(settings)
    paths = [folder / checkpoint_name(e) for e in settings["epochs"]]
    manifest = folder / "manifest.json"
    if manifest.exists() and all(p.exists() for p in paths):
        return paths
    if verbose:
        print(f"  goal pool: collecting {settings['episodes']} expert demonstrations with random targets "
              f"(once; cached in {folder})", flush=True)
    demos = collect_demos(settings["episodes"], settings["first_seed"], settings["max_steps"])
    snaps = train_bc(demos, settings["epochs"], settings["seed"], settings["batch"], settings["lr"])
    folder.mkdir(parents=True, exist_ok=True)
    for e, p in zip(settings["epochs"], paths):
        torch.save({"state_dict": snaps[e], "env_id": ENV_ID, "epochs": e, "inputs": "state11+goal4"}, p)
    manifest.write_text(json.dumps({
        "env_id": ENV_ID, "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in settings.items()},
        "demo_seeds": [d["seed"] for d in demos],
        "checkpoints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}, indent=1))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--episodes", type=int, default=DEFAULTS["episodes"])
    p.add_argument("--epochs", type=int, nargs="+", default=list(DEFAULTS["epochs"]))
    a = p.parse_args()
    for path in build_pool(a.out, episodes=a.episodes, epochs=tuple(a.epochs)):
        print(path)


if __name__ == "__main__":
    main()
