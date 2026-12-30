# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PPO policies (Stable-Baselines3) as a Fidelity Benchmark policy family (spec ``("ppo", path.zip)``).

A family trained by reinforcement learning, next to Diffusion Policy, behaviour cloning and the scripted planners.
``train_pool`` trains one PPO agent on a Modo task (state observations, delta actions, as ``training/train_ppo.py``)
and saves a snapshot after each budget of environment steps (by default 100k, 200k, 400k, 1M and 3M); the snapshots give
policies of graded quality. A stopped run resumes from its newest snapshot.

    python -m modo_sim.bench.ppo_policy --out runs/ppo --budgets 100000 200000 400000 1000000 3000000
    python -m modo_sim.bench.fidelity --world-model oracle --ppo-policies runs/ppo/*.zip --expert-eps 0 0.5

In the benchmark a PPO policy acts deterministically (the mean action) on the newest 11-number state; its delta action
is turned into the position target it commands, as for behaviour cloning, so physics and the world model execute the
same move. Stable-Baselines3 is in the ``train`` extra.

Why PPO learns here (it did not with the plain task reward): the task reward only changes once the block moves, and
a randomly acting pusher rarely reaches the block, so PPO at 100k steps saw almost no signal. Training therefore wraps
the task (``ShapedPush``; the task itself and its reward are unchanged) with shaping by the change of a potential,
in the spirit of Ng, Harada and Russell (1999): the pusher's gap to the block's outline, the block's distance to the
target, and coverage. Pulling the pusher towards the block's centre instead did not work: the T reaches 9 to 13 cm
from its centre, so the pusher kept driving into the block and pushed it about at random. Observations are scaled by
fixed constants (``scale_state``), the same in training and in the benchmark, so the network sees numbers of order
one.
"""

from __future__ import annotations

from typing import Any, cast

import argparse
import functools
from pathlib import Path
import re

import numpy as np

from modo_sim.bench.policies import Policy, _file_sha256
from modo_sim.physics.mujoco_backend import MujocoBackend

DEFAULT_BUDGETS = (100_000, 200_000, 400_000, 1_000_000, 3_000_000)   # five stages of graded quality

# Fixed scales of the 11-number state (pusher x, y, vx, vy; block x, y, cos, sin, vx, vy, yaw rate): positions over
# the workspace half-width, velocities over typical speeds.
STATE_SCALE = np.array([0.315, 0.315, 1.0, 1.0, 0.315, 0.315, 1.0, 1.0, 0.5, 0.5, 5.0], np.float32)
CONTACT_GAP = 0.01         # m: the pusher counts as at the block when its edge is this close to the block's outline
SHAPING = {"coverage": 2.0, "block": 3.0, "reach": 2.0, "scale": 10.0}
PPO_SETTINGS = {"n_steps": 1024, "batch_size": 256, "gamma": 0.99, "ent_coef": 0.005,
                "policy_kwargs": {"net_arch": [128, 128]}}


def scale_state(state: np.ndarray) -> np.ndarray:
    """The state as the PPO network sees it, in training and in the benchmark."""
    return (np.asarray(state, np.float32) / STATE_SCALE).astype(np.float32)


@functools.lru_cache(maxsize=4)
def _shapes(xml_path: str | None):
    from modo_sim.bench.plausibility import Shapes

    return Shapes.from_backend(MujocoBackend(xml_path=xml_path))


def shaping_potential(state: np.ndarray, coverage: float, target_xy: np.ndarray, shapes=None) -> float:
    """Higher is better: coverage, the block near the target, the pusher at the block's outline (not its centre)."""
    from modo_sim.bench.plausibility import footprint_distance

    shapes = shapes or _shapes(None)
    s = np.asarray(state, np.float64)
    block = float(np.linalg.norm(s[4:6] - np.asarray(target_xy, np.float64)))
    pose = np.array([[s[0], s[1], s[4], s[5], s[6], s[7]]])
    gap = float(footprint_distance(pose, shapes)[0]) - shapes.pusher_radius
    reach = max(gap - CONTACT_GAP, 0.0)
    return SHAPING["coverage"] * coverage - SHAPING["block"] * block - SHAPING["reach"] * reach


def _shaped_push_class():
    import gymnasium as gym

    class ShapedPush(gym.Wrapper):
        """Training-only wrapper: scaled observations and the shaping reward ``scale * (phi' - phi)``.

        The difference is not discounted: with a negative potential, ``gamma * phi' - phi`` pays ``(1 - gamma) * |phi|``
        for every step spent in a bad state, and an early version learned to push the block away for it.
        """

        def __init__(self, env):
            super().__init__(env)
            self.observation_space = gym.spaces.Dict(
                {"state": gym.spaces.Box(-np.inf, np.inf, shape=(11,), dtype=np.float32)})
            self._phi = 0.0

        def _potential(self, obs, info) -> float:
            backend = cast(Any, self.env.unwrapped).backend
            target_xy, _ = backend.get_target_pose()
            return shaping_potential(obs["state"], float(info.get("coverage", 0.0)), target_xy,
                                     _shapes(str(getattr(backend, "xml_path", "")) or None))

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            info = {**info, "coverage": self.env.unwrapped.backend.coverage_metrics()[0]}
            self._phi = self._potential(obs, info)
            return {"state": scale_state(obs["state"])}, info

        def step(self, action):
            obs, _, terminated, truncated, info = self.env.step(action)
            phi = self._potential(obs, info)
            reward = SHAPING["scale"] * (phi - self._phi)
            self._phi = phi
            return {"state": scale_state(obs["state"])}, float(reward), terminated, truncated, info

    return ShapedPush


class PPOPolicy(Policy):
    """A Stable-Baselines3 PPO checkpoint (``MultiInputPolicy`` on ``{"state": 11 numbers}``) as a policy."""

    def __init__(self, path: str | Path) -> None:
        from stable_baselines3 import PPO

        path = Path(path)
        self.net = PPO.load(str(path), device="cpu").policy     # only the actor-critic network is kept
        self.net.set_training_mode(False)
        self.name = path.name.removesuffix(".zip")
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()
        self._dict_obs = hasattr(self.net.observation_space, "spaces")

    def reset(self, seed: int) -> None:
        """Deterministic actions: nothing to reset."""
        self.queue = []

    def act_delta(self, state: np.ndarray) -> np.ndarray:
        s = scale_state(state)                                    # as in training (ShapedPush)
        obs = {"state": s} if self._dict_obs else s
        a, _ = self.net.predict(obs, deterministic=True)
        return np.clip(np.asarray(a, np.float64).reshape(2), -1, 1)

    def __call__(self, history):
        s = np.asarray(history[-1], np.float32)
        target = s[:2].astype(np.float64) + self.act_delta(s) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


def snapshot_name(task: str, steps: int) -> str:
    return f"ppo_{task}_{steps}.zip"


def train_pool(out: str | Path, budgets=DEFAULT_BUDGETS, env_id: str = "ModoPushT-v0", n_envs: int = 8,
               seed: int = 0, log=print, **ppo_kwargs) -> list[Path]:
    """Train one PPO agent and save a snapshot at each budget (environment steps); resume from the newest one.

    ``ppo_kwargs`` override ``PPO_SETTINGS`` (the settings that learned in the local check; see the module docstring).
    Returns the snapshot paths in budget order.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    import modo_sim  # noqa: F401  # registers the tasks

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    task = env_id.removeprefix("Modo").removesuffix("-v0").lower()
    budgets = sorted(int(b) for b in budgets)
    paths = [out / snapshot_name(task, b) for b in budgets]
    done = [b for b, p in zip(budgets, paths) if p.exists()]
    if len(done) == len(budgets):
        return paths
    settings = {**PPO_SETTINGS, **ppo_kwargs}
    vec = make_vec_env(env_id, n_envs=n_envs, seed=seed, env_kwargs={"obs_mode": "state"},
                       wrapper_class=_shaped_push_class())
    try:
        if done:
            model = PPO.load(str(out / snapshot_name(task, done[-1])), env=vec, device="cpu")
            log(f"resuming from {done[-1]:,} steps")
        else:
            model = PPO("MultiInputPolicy", vec, seed=seed, verbose=0, device="cpu", **settings)
        for b, p in zip(budgets, paths):
            if p.exists():
                continue
            todo = b - model.num_timesteps
            if todo > 0:
                model.learn(total_timesteps=todo, reset_num_timesteps=False, progress_bar=False)
            tmp = p.with_name(p.name + ".tmp.zip")
            model.save(str(tmp))
            tmp.replace(p)
            log(f"saved {p.name} after {model.num_timesteps:,} steps")
    finally:
        vec.close()
    return paths


def budget_of(path: str | Path) -> int:
    """Training steps encoded in a snapshot name (``ppo_<task>_<steps>.zip``)."""
    m = re.search(r"_(\d+)\.zip$", str(path))
    if not m:
        raise ValueError(f"not a PPO snapshot name: {path}")
    return int(m.group(1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    for path in train_pool(a.out, a.budgets, a.env_id, a.n_envs, a.seed):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
